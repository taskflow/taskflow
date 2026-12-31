#pragma once

#include "../taskflow.hpp"

namespace tf::detail {

// Struct: ElementSearchState
// shared state of the tasks spawned by parallel min_element/max_element
struct ElementSearchState {
  std::mutex mutex;
  size_t result_pos {0};  // position of the current result; guarded by mutex
};

// Constant: FIND_BLOCK_SIZE
// number of elements a find task scans between two early-stop checks
inline constexpr size_t FIND_BLOCK_SIZE = 1024;

// Struct: FindState
// shared state of the tasks spawned by parallel find_if/find_if_not
struct FindState {
  explicit FindState(size_t N) : pos {N} {}
  std::mutex mutex;         // guards the update of result and pos
  std::atomic<size_t> pos;  // position of the first match so far; N if none
};

}  // end of namespace tf::detail ---------------------------------------------

namespace tf {

// Function: make_find_if_task
template <InputIteratorLike B, InputIteratorLike E, typename T, typename UOP, PartitionerLike P = DefaultPartitioner>
auto make_find_if_task(B first, E last, T& result, UOP predicate, P part = P()) {
  
  using namespace std::string_literals;
  
  using B_t = std::decay_t<std::unwrap_ref_decay_t<B>>;
  using E_t = std::decay_t<std::unwrap_ref_decay_t<E>>;

  return [=, &result] (Runtime& rt) mutable {

    // fetch the stateful values
    B_t beg = first;
    E_t end = last;

    size_t W = rt.executor().num_workers();
    size_t N = std::distance(beg, end);
    
    if(N == 0) {
      result = end;
      return;
    }

    // only myself - no need to spawn another graph
    if(W <= 1 || N <= part.chunk_size()) {
      part([=, &result]() mutable { result = std::find_if(beg, end, predicate); })();
      return;
    }
    
    // use no more workers than the iteration count
    if(N < W) {
      W = N;
    }

    auto state = std::make_shared<detail::FindState>(N);
    result = std::next(beg, N);

    // search a partition and return true to stop the calling task
    auto search = [=, &result, prev_e=size_t{0}](size_t part_b, size_t part_e) mutable {
      std::advance(beg, part_b - prev_e);
      for(size_t x = part_b; x<part_e;) {
        // stop if there is already a match before x; reading a stale position
        // only results in extra scanning
        if(x > state->pos.load(std::memory_order_relaxed)) {
          return true;
        }
        size_t block_e = (std::min)(x + detail::FIND_BLOCK_SIZE, part_e);
        for(; x<block_e; x++, beg++) {
          if(predicate(*beg)) {
            std::lock_guard<std::mutex> lock(state->mutex);
            if(x < state->pos.load(std::memory_order_relaxed)) {
              state->pos.store(x, std::memory_order_relaxed);
              result = beg;
            }
            return true;
          }
        }
      }
      prev_e = part_e;
      return false;
    };
    
    // static partitioner
    if constexpr(part.type() == PartitionerType::STATIC) {
      for(size_t w=0, curr_b=0; w<W && curr_b < N;) {
        auto chunk_size = part.adjusted_chunk_size(N, W, w);
        auto task = part([=] () mutable { part.loop(N, W, curr_b, chunk_size, search); });
        (++w == W || (curr_b += chunk_size) >= N) ? task() : rt.silent_async(std::move(task));
      }
    }
    // dynamic partitioner
    else {
      auto next = std::make_shared<std::atomic<size_t>>(0);
      for(size_t w=0; w<W;) {
        auto task = part([=] () mutable { part.loop(N, W, *next, search); });
        (++w == W) ? task() : rt.silent_async(std::move(task));
      }
    }
  };
}

// Function: make_find_if_not_task
template <InputIteratorLike B, InputIteratorLike E, typename T, typename UOP, PartitionerLike P = DefaultPartitioner>
auto make_find_if_not_task(B first, E last, T& result, UOP predicate, P part = P()) {
  return make_find_if_task(first, last, result,
    [predicate] (auto&& v) mutable { return !predicate(std::forward<decltype(v)>(v)); },
    part
  );
}

// Function: make_min_element_task
template <InputIteratorLike B, InputIteratorLike E, typename T, typename C, PartitionerLike P = DefaultPartitioner>
auto make_min_element_task(B first, E last, T& result, C comp, P part = P()) {
  
  using namespace std::string_literals;

  using B_t = std::decay_t<std::unwrap_ref_decay_t<B>>;
  using E_t = std::decay_t<std::unwrap_ref_decay_t<E>>;

  return [=, &result] (Runtime& rt) mutable {

    // fetch the iterator values
    B_t beg = first;
    E_t end = last;

    size_t W = rt.executor().num_workers();
    size_t N = std::distance(beg, end);
    
    if(N == 0) {
      result = end;
      return;
    }

    // only myself - no need to spawn another graph
    if(W <= 1 || N <= part.chunk_size()) {
      part([=, &result] () mutable { result = std::min_element(beg, end, comp); })();
      return;
    }

    // use no more workers than the iteration count
    if(N < W) {
      W = N;
    }
    
    auto state = std::make_shared<detail::ElementSearchState>();
    
    // initialize the result to the first element (position 0)
    result = beg;

    // static partitioner
    if constexpr(part.type() == PartitionerType::STATIC) {
      
      for(size_t w=0, curr_b=0; w<W && curr_b < N;) {
        
        auto chunk_size = part.adjusted_chunk_size(N, W, w);
        
        auto task = part([=, &result] () mutable {

          std::advance(beg, curr_b);

          T smallest = beg;
          size_t smallest_pos = curr_b;
        
          // loop reduce
          part.loop(N, W, curr_b, chunk_size,
            [=, &smallest, &smallest_pos, prev_e=curr_b](size_t part_b, size_t part_e) mutable {
              std::advance(beg, part_b - prev_e);
              for(size_t x=part_b; x<part_e; x++, beg++) {
                if(comp(*beg, *smallest)) {
                  smallest = beg;
                  smallest_pos = x;
                }
              }
              prev_e = part_e;
            }
          ); 
          
          // final reduce - an earlier position wins ties, whereas a later 
          // position must be strictly smaller
          std::lock_guard<std::mutex> lock(state->mutex);
          if(smallest_pos < state->result_pos ? !comp(*result, *smallest) : 
                                                 comp(*smallest, *result)) {
            result = smallest;
            state->result_pos = smallest_pos;
          }
        });
        
        (++w == W || (curr_b += chunk_size) >= N) ? task() : rt.silent_async(std::move(task));
      }
    }
    // dynamic partitioner
    else {
      auto next = std::make_shared<std::atomic<size_t>>(0);
      
      for(size_t w=0; w<W;) {

        auto task = part([=, &result] () mutable {

          // claim one element to initialize the local result
          size_t s0 = next->fetch_add(1, std::memory_order_relaxed);

          if(s0 >= N) {
            return;
          }

          std::advance(beg, s0);

          T smallest = beg++;
          size_t smallest_pos = s0;
          
          // loop reduce
          part.loop(N, W, *next, 
            [=, &smallest, &smallest_pos, prev_e=s0+1](size_t part_b, size_t part_e) mutable {
              std::advance(beg, part_b - prev_e);
              for(size_t x=part_b; x<part_e; x++, beg++) {
                if(comp(*beg, *smallest)) {
                  smallest = beg;
                  smallest_pos = x;
                }
              }
              prev_e = part_e;
            }
          ); 
          
          // final reduce - an earlier position wins ties, whereas a later 
          // position must be strictly smaller
          std::lock_guard<std::mutex> lock(state->mutex);
          if(smallest_pos < state->result_pos ? !comp(*result, *smallest) : 
                                                 comp(*smallest, *result)) {
            result = smallest;
            state->result_pos = smallest_pos;
          }
        });
        (++w == W) ? task() : rt.silent_async(std::move(task));
      }
    }
  };
}

// Function: make_max_element_task
// The first largest element under comp is the first smallest element under 
// comp with its two arguments swapped.
template <InputIteratorLike B, InputIteratorLike E, typename T, typename C, PartitionerLike P = DefaultPartitioner>
auto make_max_element_task(B first, E last, T& result, C comp, P part = P()) {
  return make_min_element_task(first, last, result,
    [comp] (auto&& a, auto&& b) mutable { return comp(b, a); }, 
    part
  );
}


// Function: find_if
template <InputIteratorLike B, InputIteratorLike E, typename T, typename UOP, PartitionerLike P>
Task tf::FlowBuilder::find_if(B first, E last, T& result, UOP predicate, P part) {
  return emplace(make_find_if_task(first, last, result, predicate, part));
}

// Function: find_if_not
template <InputIteratorLike B, InputIteratorLike E, typename T, typename UOP, PartitionerLike P>
Task tf::FlowBuilder::find_if_not(B first, E last, T& result, UOP predicate, P part) {
  return emplace(make_find_if_not_task(first, last, result, predicate, part));
}

// ----------------------------------------------------------------------------
// min_element
// ----------------------------------------------------------------------------

// Function: min_element
template <InputIteratorLike B, InputIteratorLike E, typename T, typename C, PartitionerLike P>
Task FlowBuilder::min_element(B first, E last, T& result, C comp, P part) {
  return emplace(make_min_element_task(first, last, result, comp, part));
}

// ----------------------------------------------------------------------------
// max_element
// ----------------------------------------------------------------------------

// Function: max_element
template <InputIteratorLike B, InputIteratorLike E, typename T, typename C, PartitionerLike P>
Task FlowBuilder::max_element(B first, E last, T& result, C comp, P part) {
  return emplace(make_max_element_task(first, last, result, comp, part));
}

}  // end of namespace tf -----------------------------------------------------
