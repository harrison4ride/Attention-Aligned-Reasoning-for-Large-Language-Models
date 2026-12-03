# Few-Shot Demonstrations

One file per task, `<task>.txt`, with worked examples in ATAR's plan/action JSON
format. Each example introduces its question with the task's question prefix
(`Q: ` or `Original problem: `), then `JSON Reasoning:`, then one JSON object
whose keys are plan steps and whose values are the actions. The last entry of
every object is the final answer.

| Task | Demonstrations | Source |
| --- | ---: | --- |
| GSM8K | 8 | the original experiment scripts |
| AQuA | 3 | the original experiment scripts |
| MATH-500 | 4 | problems from the MATH training set with worked derivations |
| StrategyQA | 6 | the six standard StrategyQA chain-of-thought questions |
| T4D | 5 | written for this repository (see below) |
| BBH subtasks | 3 each | the BIG-Bench Hard chain-of-thought questions |

Every T4D test question asks "Who among the individuals would benefit from
receiving helpful information?". The demonstrations have that form and cover
two- and three-person option lists, distractor sentences, a bystander who sees
the object move, and a person who leaves and enters another room.
