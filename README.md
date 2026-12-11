# Intro to Life-Cycle Models

Gradually build up a life-cycle model, one model at a time, using [VFI Toolkit](https://www.vfitoolkit.com/).
Each model has a short explanation in the pdf and the code that implements it: read the pdf description of a model, then look through the code.

- pdf: [Documentation/LifeCycleModels.pdf](Documentation/LifeCycleModels.pdf)
- Blog post introducing the series: https://www.vfitoolkit.com/updates-blog/2021/an-introduction-to-life-cycle-models/

## Contents

| Models | Folder | Topic |
|---|---|---|
| 1-10 | top level | basics: consumption-leisure, savings, retirement, death, bequests, shocks |
| 11-19 | top level | more basics: persistent and transitory shocks, Epstein-Zin, panel data, model statistics, borrowing constraints, precautionary savings |
| 20-30 | Models20to30 | age-dependent and medical shocks, growth, permanent types, two decision variables, semi-exogenous states, faster solutions |
| 31-35 | Models31to35 | portfolio choice |
| 36-39 | Models36to39 | behavioural: quasi-hyperbolic discounting, temptation, prospect theory, ambiguity aversion |
| 40-44 | Models40to44 | two and three endogenous states (housing, experience assets) |
| 45-50 | Models45to50 | GMM estimation |
| A1-A12 | ModelsAppendixA | alternative exogenous shock processes |
| | Assignments | assignments |

## Requirements

- Matlab
- an NVIDIA GPU
- [VFI Toolkit](https://github.com/vfitoolkit/VFIToolkit-matlab) on the Matlab path

## Running

Each model runs on its own, e.g. `LifeCycleModel14`.
`TestTheLifeCycleModels.m` runs all of them (set `doPart` to choose which groups).

## Questions

Use the forum: https://discourse.vfitoolkit.com/
