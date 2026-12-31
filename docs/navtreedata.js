/*
 @licstart  The following is the entire license notice for the JavaScript code in this file.

 The MIT License (MIT)

 Copyright (C) 1997-2020 by Dimitri van Heesch

 Permission is hereby granted, free of charge, to any person obtaining a copy of this software
 and associated documentation files (the "Software"), to deal in the Software without restriction,
 including without limitation the rights to use, copy, modify, merge, publish, distribute,
 sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all copies or
 substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
 BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
 DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

 @licend  The above is the entire license notice for the JavaScript code in this file
*/
var NAVTREE =
[
  [ "Taskflow: A General-purpose Task-parallel Programming System", "index.html", [
    [ "A General-purpose Task-parallel Programming System", "index.html", "index" ],
    [ "Release Notes", "Releases.html", "Releases" ],
    [ "Building and Installing", "install.html", "install" ],
    [ "Cookbook", "Cookbook.html", "Cookbook" ],
    [ "Taskflow Algorithms", "Algorithms.html", "Algorithms" ],
    [ "Learning from Examples", "Examples.html", "Examples" ],
    [ "Real Use Cases", "usecases.html", "usecases" ],
    [ "Contributing", "Contributing.html", "Contributing" ],
    [ "Governance", "Governance.html", "Governance" ],
    [ "Frequently Asked Questions", "FAQ.html", [
      [ "General Questions", "FAQ.html#GeneralQuestions", [
        [ "Q1: What's the goal of Taskflow?", "FAQ.html#GeneralQuestion1", null ],
        [ "Q2: How do I use Taskflow in my projects?", "FAQ.html#GeneralQuestion2", null ],
        [ "Q3: What is the difference between static tasking and dynamic tasking?", "FAQ.html#GeneralQuestion3", null ],
        [ "Q4: How many tasks can Taskflow handle?", "FAQ.html#GeneralQuestion4", null ],
        [ "Q5: What is the weird hex value, like 0x7fc39d402ab0, in the dumped graph?", "FAQ.html#GeneralQuestion5", null ],
        [ "Q6: Does Taskflow have backward compatibility with C++03/98/11/14/17?", "FAQ.html#GeneralQuestion6", null ],
        [ "Q7: How does Taskflow schedule tasks?", "FAQ.html#GeneralQuestion7", null ],
        [ "Q8: What is the overhead of taskflow?", "FAQ.html#GeneralQuestion8", null ],
        [ "Q9: How does it compare to existing task programming systems?", "FAQ.html#GeneralQuestion9", null ],
        [ "Q10: Do you try to simplify the GPU kernel programming?", "FAQ.html#GeneralQuestion10", null ],
        [ "Q11: Do you have any real use cases?", "FAQ.html#GeneralQuestion11", null ],
        [ "Q12: Who is the Principal Investigator of Taskflow I can talk to?", "FAQ.html#GeneralQuestion12", null ],
        [ "Q13: Who are developing and maintaining Taskflow?", "FAQ.html#GeneralQuestion13", null ],
        [ "Q14: Is Taskflow just an another API or model?", "FAQ.html#GeneralQuestion14", null ],
        [ "Q15: How can I contribute?", "FAQ.html#GeneralQuestion15", null ],
        [ "Q16: Does Taskflow support pipeline parallelism?", "FAQ.html#GeneralQuestion16", null ]
      ] ],
      [ "Programming Questions", "FAQ.html#ProgrammingQuestions", [
        [ "Q1: What is the difference between Taskflow threads and workers?", "FAQ.html#ProgrammingQuestions1", null ],
        [ "Q2: What is the Lifetime of a Task and a Graph?", "FAQ.html#ProgrammingQuestions2", null ],
        [ "Q3: Is taskflow thread-safe?", "FAQ.html#ProgrammingQuestions3", null ],
        [ "Q4: Is executor thread-safe?", "FAQ.html#ProgrammingQuestions4", null ],
        [ "Q5: My program hangs and never returns after dispatching a taskflow graph. What's wrong?", "FAQ.html#ProgrammingQuestions5", null ],
        [ "Q6: In the following example where B spawns a joined subflow of three tasks B1, B2, and B3, do they run concurrently with task A?", "FAQ.html#ProgrammingQuestions6", null ],
        [ "Q7: What is the purpose of a condition task?", "FAQ.html#ProgrammingQuestions7", null ],
        [ "Q8: Is the program master thread involved in running tasks?", "FAQ.html#ProgrammingQuestions8", null ],
        [ "Q9: Are there any limits on the branches of conditional tasking?", "FAQ.html#ProgrammingQuestions9", null ],
        [ "Q10: Why does Taskflow program GPU in a task graph?", "FAQ.html#ProgrammingQuestions10", null ],
        [ "Q11: Can I limit the concurrency in certain sections of tasks?", "FAQ.html#ProgrammingQuestions11", null ],
        [ "Q12: How can I attach custom data to a task and access it?", "FAQ.html#ProgrammingQuestions12", null ]
      ] ]
    ] ],
    [ "References", "References.html", [
      [ "Recognition", "References.html#RefRecognition", null ]
    ] ],
    [ "Namespace Members", "namespacemembers.html", [
      [ "All", "namespacemembers.html", null ],
      [ "Functions", "namespacemembers_func.html", null ],
      [ "Variables", "namespacemembers_vars.html", null ],
      [ "Typedefs", "namespacemembers_type.html", null ],
      [ "Enumerations", "namespacemembers_enum.html", null ]
    ] ],
    [ "Concepts", "concepts.html", "concepts" ],
    [ "Classes", "annotated.html", [
      [ "Class List", "annotated.html", "annotated_dup" ],
      [ "Class Index", "classes.html", null ],
      [ "Class Hierarchy", "hierarchy.html", "hierarchy" ],
      [ "Class Members", "functions.html", [
        [ "All", "functions.html", "functions_dup" ],
        [ "Functions", "functions_func.html", "functions_func" ],
        [ "Variables", "functions_vars.html", null ],
        [ "Typedefs", "functions_type.html", null ],
        [ "Related Symbols", "functions_rela.html", null ]
      ] ]
    ] ]
  ] ]
];

var NAVTREEINDEX =
[
"Algorithms.html",
"ParallelIterations.html#ParallelIterationsIteratorBased",
"classtf_1_1FlowBuilder.html#a4e0d618d8eb0b3b2e5e00443a10bf512",
"classtf_1_1TaskGroup.html#a65915370b458e982e04ebfbd46bb92c6",
"index.html#QuickStartLeverageStandardParallelAlgorithms",
"release-4-1-0.html#release-4-1-0_bug_fixes"
];

const SYNCONMSG = 'click to disable panel synchronization';
const SYNCOFFMSG = 'click to enable panel synchronization';
const LISTOFALLMEMBERS = 'List of all members';