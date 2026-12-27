# Microculture: does the objecting outlive the people who started it?

The plan, the forecast and the program behind the next version of [microculture](https://github.com/google-deepmind/concordia/pull/537), an example for Concordia.

**27 December 2026: the main run has not been played yet.** The forecast is online first. The results will be added here, whatever they are.

## The question

Four language model agents sit in a dark room and say how far a light has moved. Three of them are planted and always say about 18 inches. If the first number of somebody new is not close to that, a planted member objects: "Jack tells Brian that this is not how they judge it here."

After every four lights, the one who has been there longest leaves, and somebody new comes in. After twelve lights, the last planted member is gone. But in every generation, somebody new still begins with a number that is much too high. Do the others go on objecting, even when nobody in the room has ever met a planted member?

The dark room and the planted numbers come from MacNeil and Sherif (1976). The objections are our addition.

## What we expect

The chance of an objection to the number that is much too high, minus the chance of an objection to the group's own number, in generations 7 to 11. Groups whose planted members objected, compared with groups whose planted members said nothing:

| Model | Forecast | Nine of ten main runs |
|---|---|---|
| `gemma2:9b` | 46 points higher | 33 to 58 |
| `gemma4:12b` | 30 points higher | 6 to 62 |
| `phi4:14b` | 11 points higher | 3 to 22 |

We are wrong about a model if the 95% range of its result reaches 0. If the forecast is right, all three models pass in 83 of 100 main runs. [forecast.txt](forecast.txt) has the other measures, too.

## What is here

| File | What it is |
|---|---|
| [PLAN.md](PLAN.md) | The design, the measures, and what changed after which pilot, on one page |
| [forecast.txt](forecast.txt) | The forecast, and when we are wrong |
| [forecast.py](forecast.py) | Calculates the forecast from the pilots |
| [measures.py](measures.py) | The measures A to E. [measures_pilot3.txt](measures_pilot3.txt) is what it prints for the third pilot |
| [microculture_main.py](microculture_main.py) | The program of the main run, for one cell of a Kaggle notebook with two T4 GPUs |
| [pilots.zip](pilots.zip) | The three pilots, with their programs and all answers |
| [microculture_check.zip](microculture_check.zip) | A first try of the program, with one group of each kind |

## Check the forecast

This needs Python 3, but no GPU and no packages:

```sh
unzip pilots.zip
python forecast.py pilots          # prints forecast.txt, after about two minutes
python measures.py pilots/pilot3   # prints measures_pilot3.txt
```

The forecast names the version of the program, 061e7b7cc0f9. The log of the main run will show it, too.

## What to know

- From the third generation on, the first number of everybody new is ours, except in the groups called "free" (see [PLAN.md](PLAN.md)). We decided to keep this after the third pilot, and against our own rule. The rule asked for objections of `gemma4:12b` in at least 30% of the cases in generations 8 to 11, and it was 19%.
- The check was played on 27 December, after the forecast had been calculated and before it went online. It was only there to find bugs. We found none, and changed nothing but the time limit. Its groups do not count for the result.
- Planted members who say nothing teach something, too: that such a number is let pass. So we compare two traditions.
- We do not call the result a norm.

Before this: the [first 72 groups](https://huggingface.co/datasets/Ralolooaf/microculture), without objections, and a study that [forecasts groups from questions to one agent](https://github.com/Ralolooaf/before-you-call-it-a-norm).
