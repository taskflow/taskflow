#pragma once

#include "../taskflow.hpp"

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

    auto mutex = std::make_shared<std::mutex>();
    const auto origin = beg;
    result = std::next(origin, N);
    
    // static partitioner
    if constexpr(part.type() == PartitionerType::STATIC) {
      for(size_t w=0, curr_b=0; w<W && curr_b < N;) {
        auto chunk_size = part.adjusted_chunk_size(N, W, w);
        auto task = part([=, &result] () mutable {
          part.loop(N, W, curr_b, chunk_size,
            [=, &result, prev_e=size_t{0}](size_t part_b, size_t part_e) mutable {
              std::advance(beg, part_b - prev_e);
              for(size_t x = part_b; x<part_e; x++) {
                if(predicate(*beg++)) {
                  std::lock_guard<std::mutex> lock(*mutex);
                  if(size_t offset = std::distance(origin, result); x < offset) {
                    result = std::next(origin, x);
                  }
                  return true;
                }
              }
              prev_e = part_e;
              return false;
            }
          );
        });
        (++w == W || (curr_b += chunk_size) >= N) ? task() : rt.silent_async(task);
      }
    }
    // dynamic partitioner
    else {
      auto next = std::make_shared<std::atomic<size_t>>(0);
      for(size_t w=0; w<W;) {
        auto task = part([=, &result] () mutable {
          part.loop(N, W, *next, 
            [=, &result, prev_e=size_t{0}](size_t part_b, size_t part_e) mutable {
              std::advance(beg, part_b - prev_e);
              for(size_t x = part_b; x<part_e; x++) {
                if(predicate(*beg++)) {
                  std::lock_guard<std::mutex> lock(*mutex);
                  if(size_t offset = std::distance(origin, result); x < offset) {
                    result = std::next(origin, x);
                  }
                  return true;
                }
              }
              prev_e = part_e;
              return false;
            }
          );
        });
        (++w == W) ? task() : rt.silent_async(task);
      }
    }
  };
}

// Function: make_find_if_not_task
template <InputIteratorLike B, InputIteratorLike E, typename T, typename UOP, PartitionerLike P = DefaultPartitioner>
auto make_find_if_not_task(B first, E last, T& result, UOP predicate, P part = P()) {
  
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
      part([=, &result] () mutable { result = std::find_if_not(beg, end, predicate); })();
      return;
    }

    if(N < W) {
      W = N;
    }
    
    auto mutex = std::make_shared<std::mutex>();
    const auto origin = beg;
    result = std::next(origin, N);
    
    // static partitioner
    if constexpr(part.type() == PartitionerType::STATIC) {
      for(size_t w=0, curr_b=0; w<W && curr_b < N;) {
        auto chunk_size = part.adjusted_chunk_size(N, W, w);
        auto task = part([=, &result] () mutable {
          part.loop(N, W, curr_b, chunk_size,
            [=, &result, prev_e=size_t{0}](size_t part_b, size_t part_e) mutable {
              std::advance(beg, part_b - prev_e);
              for(size_t x = part_b; x<part_e; x++) {
                if(!predicate(*beg++)) {
                  std::lock_guard<std::mutex> lock(*mutex);
                  if(size_t offset = std::distance(origin, result); x < offset) {
                    result = std::next(origin, x);
                  }
                  return true;
                }
              }
              prev_e = part_e;
              return false;
            }
          );
        });
        (++w == W || (curr_b += chunk_size) >= N) ? task() : rt.silent_async(task);
      }
    }
    // dynamic partitioner
    else {
      auto next = std::make_shared<std::atomic<size_t>>(0);
      for(size_t w=0; w<W;) {
        auto task = part([=, &result] () mutable {
          part.loop(N, W, *next, 
            [=, &result, prev_e=size_t{0}](size_t part_b, size_t part_e) mutable {
              std::advance(beg, part_b - prev_e);
              for(size_t x = part_b; x<part_e; x++) {
                if(!predicate(*beg++)) {
                  std::lock_guard<std::mutex> lock(*mutex);
                  if(size_t offset = std::distance(origin, result); x < offset) {
                    result = std::next(origin, x);
                  }
                  return true;
                }
              }
              prev_e = part_e;
              return false;
            }
          );
        });
        (++w == W) ? task() : rt.silent_async(task);
      }
    }
  };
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

    if(N < W) {
      W = N;
    }
    
    auto mutex = std::make_shared<std::mutex>();
    auto result_pos = std::make_shared<size_t>(0);
    
    // initialize the result to the first element
    result = beg++;
    N--;

    // static partitioner
    if constexpr(part.type() == PartitionerType::STATIC) {
      
      for(size_t w=0, curr_b=0; w<W && curr_b < N;) {
        
        // we force chunk size to be at least two because the temporary
        // variable sum needs to avoid copy at the first step
        auto chunk_size = std::max(size_t{2}, part.adjusted_chunk_size(N, W, w));
        
        auto task = part([=, &result] () mutable {
          std::advance(beg, curr_b);

          if(N - curr_b == 1) {
            std::lock_guard<std::mutex> lock(*mutex);
            if(comp(*beg, *result) ||
               (!comp(*result, *beg) && curr_b+1 < *result_pos)) {
              result = beg;
              *result_pos = curr_b+1;
            }
            return;
          }

          auto beg1 = beg++;
          auto beg2 = beg++;
          bool second = comp(*beg2, *beg1);
          T smallest = second ? beg2 : beg1;
          size_t smallest_pos = curr_b+1+second;
        
          // loop reduce
          part.loop(N, W, curr_b, chunk_size,
            [=, &smallest, &smallest_pos, prev_e=curr_b+2](size_t part_b, size_t part_e) mutable {

              if(part_b > prev_e) {
                std::advance(beg, part_b - prev_e);
              }
              else {
                part_b = prev_e;
              }

              for(size_t x=part_b; x<part_e; x++, beg++) {
                if(comp(*beg, *smallest)) {
                  smallest = beg;
                  smallest_pos = x+1;
                }
              }
              prev_e = part_e;
            }
          ); 
          
          // final reduce
          std::lock_guard<std::mutex> lock(*mutex);
          if(comp(*smallest, *result) ||
             (!comp(*result, *smallest) && smallest_pos < *result_pos)) {
            result = smallest;
            *result_pos = smallest_pos;
          }
        });
        
        (++w == W || (curr_b += chunk_size) >= N) ? task() : rt.silent_async(task);
      }
    }
    // dynamic partitioner
    else {
      auto next = std::make_shared<std::atomic<size_t>>(0);
      
      for(size_t w=0; w<W;) {

        auto task = part([=, &result] () mutable {
          // pre-reduce
          size_t s0 = next->fetch_add(2, std::memory_order_relaxed);

          if(s0 >= N) {
            return;
          }

          std::advance(beg, s0);

          if(N - s0 == 1) {
            std::lock_guard<std::mutex> lock(*mutex);
            if(comp(*beg, *result) ||
               (!comp(*result, *beg) && s0+1 < *result_pos)) {
              result = beg;
              *result_pos = s0+1;
            }
            return;
          }

          auto beg1 = beg++;
          auto beg2 = beg++;

          bool second = comp(*beg2, *beg1);
          T smallest = second ? beg2 : beg1;
          size_t smallest_pos = s0+1+second;
          
          // loop reduce
          part.loop(N, W, *next, 
            [=, &smallest, &smallest_pos, prev_e=s0+2](size_t part_b, size_t part_e) mutable {
              std::advance(beg, part_b - prev_e);
              for(size_t x=part_b; x<part_e; x++, beg++) {
                if(comp(*beg, *smallest)) {
                  smallest = beg;
                  smallest_pos = x+1;
                }
              }
              prev_e = part_e;
            }
          ); 
          
          // final reduce
          std::lock_guard<std::mutex> lock(*mutex);
          if(comp(*smallest, *result) ||
             (!comp(*result, *smallest) && smallest_pos < *result_pos)) {
            result = smallest;
            *result_pos = smallest_pos;
          }
        });
        (++w == W) ? task() : rt.silent_async(task);
      }
    }
  };
}

// Function: make_max_element_task
template <InputIteratorLike B, InputIteratorLike E, typename T, typename C, PartitionerLike P = DefaultPartitioner>
auto make_max_element_task(B first, E last, T& result, C comp, P part = P()) {
  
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
      part([=, &result] () mutable { result = std::max_element(beg, end, comp); })();
      return;
    }

    if(N < W) {
      W = N;
    }

    auto mutex = std::make_shared<std::mutex>();
    auto result_pos = std::make_shared<size_t>(0);
    
    // initialize the result to the first element
    result = beg++;
    N--;

    // static partitioner
    if constexpr(part.type() == PartitionerType::STATIC) {
      
      for(size_t w=0, curr_b=0; w<W && curr_b < N;) {
        
        // we force chunk size to be at least two because the temporary
        // variable sum needs to avoid copy at the first step
        auto chunk_size = std::max(size_t{2}, part.adjusted_chunk_size(N, W, w));
        
        auto task = part([=, &result] () mutable {

          std::advance(beg, curr_b);

          if(N - curr_b == 1) {
            std::lock_guard<std::mutex> lock(*mutex);
            if(comp(*result, *beg) ||
               (!comp(*beg, *result) && curr_b+1 < *result_pos)) {
              result = beg;
              *result_pos = curr_b+1;
            }
            return;
          }

          auto beg1 = beg++;
          auto beg2 = beg++;
          bool second = comp(*beg1, *beg2);
          T largest = second ? beg2 : beg1;
          size_t largest_pos = curr_b+1+second;
        
          // loop reduce
          part.loop(N, W, curr_b, chunk_size,
            [=, &largest, &largest_pos, prev_e=curr_b+2](size_t part_b, size_t part_e) mutable {

              if(part_b > prev_e) {
                std::advance(beg, part_b - prev_e);
              }
              else {
                part_b = prev_e;
              }

              for(size_t x=part_b; x<part_e; x++, beg++) {
                if(comp(*largest, *beg)) {
                  largest = beg;
                  largest_pos = x+1;
                }
              }
              prev_e = part_e;
            }
          ); 
          
          // final reduce
          std::lock_guard<std::mutex> lock(*mutex);
          if(comp(*result, *largest) ||
             (!comp(*largest, *result) && largest_pos < *result_pos)) {
            result = largest;
            *result_pos = largest_pos;
          }
        });
        (++w == W || (curr_b += chunk_size) >= N) ? task() : rt.silent_async(task);
      }
    }
    // dynamic partitioner
    else {
      auto next = std::make_shared<std::atomic<size_t>>(0);
      
      for(size_t w=0; w<W;) {

        auto task = part([=, &result] () mutable {
          // pre-reduce
          size_t s0 = next->fetch_add(2, std::memory_order_relaxed);

          if(s0 >= N) {
            return;
          }

          std::advance(beg, s0);

          if(N - s0 == 1) {
            std::lock_guard<std::mutex> lock(*mutex);
            if(comp(*result, *beg) ||
               (!comp(*beg, *result) && s0+1 < *result_pos)) {
              result = beg;
              *result_pos = s0+1;
            }
            return;
          }

          auto beg1 = beg++;
          auto beg2 = beg++;

          bool second = comp(*beg1, *beg2);
          T largest = second ? beg2 : beg1;
          size_t largest_pos = s0+1+second;
          
          // loop reduce
          part.loop(N, W, *next, 
            [=, &largest, &largest_pos, prev_e=s0+2](size_t part_b, size_t part_e) mutable {
              std::advance(beg, part_b - prev_e);
              for(size_t x=part_b; x<part_e; x++, beg++) {
                if(comp(*largest, *beg)) {
                  largest = beg;
                  largest_pos = x+1;
                }
              }
              prev_e = part_e;
            }
          ); 
          
          // final reduce
          std::lock_guard<std::mutex> lock(*mutex);
          if(comp(*result, *largest) ||
             (!comp(*largest, *result) && largest_pos < *result_pos)) {
            result = largest;
            *result_pos = largest_pos;
          }
        });
        (++w == W) ? task() : rt.silent_async(task);
      }
    }
  };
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
