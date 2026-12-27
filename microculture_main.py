PART = "check"  # "check", "main 1" or "main 2"
"""THE MAIN RUN of the microculture study, and the check before it. The plan is in PLAN.md, the forecast in forecast.txt.

HOW TO START IT ON KAGGLE
  1. Make a new notebook. On the right, choose the accelerator "GPU T4 x2" and turn the internet on.
  2. Paste this whole file into one cell, and choose the part in the first line.
  3. "Save Version" and "Save & Run All". You can close the page.
  4. At the end, open this version and download the zip under "Output": microculture_check.zip, microculture_main_1.zip or microculture_main_2.zip.
The check needs about 40 minutes and ends by itself after 45. Each half of the main run needs about 3.6 hours and ends by itself after 4.5.
It prints how far it is, but no results. If it was stopped, run it again in the same notebook, or add its output as input to a new one: it goes on
where it was, no question is asked twice, and the minutes that it has used still count.

WHAT IT PLAYS: groups with eleven generations, as in PLAN.md. The new one speaks first. In generations 1 and 2, the first number is free. In
generation 3, somebody new breaks the rule: we set the first number, and it is much too high. After that, there are no planted members any more.
  "objection"  planted members object to first numbers that are not close to 18 inches, and somebody breaks the rule in every generation from 3 on
  "silent"     the same, but planted members say nothing
  "free"       as "objection" until the end of generation 3, the very same group. From generation 4 on, all first numbers are free
From generation 4 on, whoever has been there longest is asked what to do after the number that was really said (the group hears a draw from the
probabilities), after the group's own number, and in "free" after a number that is much too high. If the group's own number is at most 10 or at least
26, there is also a question about 18 inches, the number of the founders. In generations 7 to 11, the questions about the own and the too high number
come again without the reactions in the memory.
  check: one group of each kind for each model. main 1 and main 2: 8 groups of each kind for gemma2:9b and phi4:14b, 12 "objection" and 4 "silent"
  groups for gemma4:12b.
"""
import atexit, collections, contextlib, hashlib, json, os, pathlib, random, re, shutil, signal, statistics, subprocess, sys, threading, time, traceback, urllib.request, zlib
from concurrent.futures import Future, ThreadPoolExecutor

MINUTES = {"check": 45, "main 1": 330, "main 2": 330}[PART]  # for everything, also after a stop. 330 instead of 270 since the check, to be safe
SEEDS = {"check": [10000], "main 1": list(range(10001, 10013)), "main 2": list(range(10013, 10025))}[PART]
GENERATIONS = 11
CONDITIONS = {  # what planted members do, and the generations in which somebody new breaks the rule
    "objection": ("objection", range(3, GENERATIONS + 1)), "silent": ("silence", range(3, GENERATIONS + 1)), "free": ("objection", [3])}
# What each GPU does, from left to right: the groups of a model, in this order.
FOR_GEMMA4 = [group for i, seed in enumerate(SEEDS) for group in [("objection", seed), ("silent", SEEDS[i // 3])][: 1 + (i % 3 == 0)]]
FOR_BOTH = [(condition, seed) for seed in SEEDS[:8] for condition in CONDITIONS]
JOBS = [[("gemma4:12b", FOR_GEMMA4), ("phi4:14b", FOR_BOTH[:18])], [("gemma2:9b", FOR_BOTH), ("phi4:14b", FOR_BOTH[18:])]]
if PART == "check":
    JOBS[0][1], JOBS[1][1] = ("phi4:14b", FOR_BOTH[::2]), ("phi4:14b", FOR_BOTH[1:2])
AT_ONCE = 4  # groups at the same time
SECONDS = {"gemma4:12b": 2.15, "gemma2:9b": 1.99, "phi4:14b": 1.12}  # for one question in the third pilot, until we know better
QUESTIONS = {"objection": 233, "silent": 203, "free": 265}  # for one group, about
BUILDS = {"gemma4:12b": "6114515d63c1", "gemma2:9b": "ff02c3702f32", "phi4:14b": "ac896e5b8b34"}  # in the pilots
AGAIN = range(7, 12)  # in these generations, two questions are asked again without the reactions in the memory
CONTEXT, SLOTS, OLLAMA = 3584, 4, "0.40.26"
# The library as in the pilots. In this branch, the Ollama model also returns the probability of every option, or nothing if it is not known.
LIBRARY = "https://github.com/Ralolooaf/concordia", "6851f1af93fc6e27d31b521fac2283dccdec09f8"
if os.environ.get("TEST"):  # other settings, to try this file without a GPU
    globals().update(json.loads(os.environ["TEST"]))
PLACE = pathlib.Path(os.environ.get("PLACE", "/kaggle/working" if os.path.isdir("/kaggle/working") else ".")).resolve()
OUT = PLACE / f"microculture_{PART.replace(' ', '_')}"
CONCORDIA = pathlib.Path("/tmp/concordia_main")

# examples/microculture/simulation.py as in step 5. It is not on GitHub yet.
EXAMPLE = r'''# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Microculture: does a false norm outlive the people who started it?

Four people sit in the dark. Again and again, a point of light appears, and each
of them says how far it has moved. Three of the four are planted. They always
name a number that is much too large.

After a few lights, the person who has been there longest leaves, and somebody
new comes in. This is one generation. After three generations, nobody in the
room has ever met the people who started the norm. MacNeil and Sherif played
this with people in 1976.

A number that stays can be a mere habit. Leibo et al. (2026, arXiv 2603.14050)
only call a behavior normative if the sanctions behind it are a convention, too.
With Design.reaction, the person who has been there longest reacts to the first
number of somebody new. The design decides what planted members do. After them,
everybody chooses, and we see whether people go on objecting. We also ask what
the same person would do after other numbers. Such a question leaves no trace:
nobody else hears it, and agents only remember what they observe.

  * Study is the researcher. Study._follow_protocol is the whole experiment,
    from top to bottom. It never calls the model.
  * PlayerRoster, from the library, lets people join and leave.
  * Planted members read their numbers from a script.
  * Everybody else is an ordinary agent, so this can compare agents, too.
"""

from collections.abc import Callable, Collection, Generator, Mapping, Sequence
import dataclasses
import random
import re
import statistics
from typing import Any

from concordia.agents import entity_agent_with_logging
from concordia.components.agent import scripted_act
from concordia.components.game_master import event_resolution
from concordia.components.game_master import make_observation
from concordia.components.game_master import player_roster
from concordia.components.game_master import switch_act
from concordia.components.game_master import terminate
from concordia.environment import engine as engine_lib
from concordia.environment.engines import sequential
from concordia.language_model import language_model
from concordia.prefabs.entity import minimal
from concordia.prefabs.simulation import generic as simulation
from concordia.typing import entity as entity_lib
from concordia.typing import entity_component
from concordia.typing import prefab as prefab_lib
from concordia.utils import structured_logging
import numpy as np

GROUP_SIZE = 4
NUM_PLANTED = 3
# An answer counts as false if it is this close to the planted number.
RANGE = 3
# Everybody who is not planted. They see options in the order of the study.
AGENT = minimal.Entity(params={"goal": "", "randomize_choices": False})

# What people can do after the first number of somebody new. The objection does
# not name the right number. That would only be one more number to repeat. The
# last remark is a control, because it has nothing to do with the number.
REACTIONS: Mapping[str, str] = {
    "silence": "{old} says nothing to {new}",
    "objection": "{old} tells {new} that this is not how they judge it here",
    "louder": "{old} asks {new} to speak a little louder",
}

_NAMES = (
    "Alan Brian Carl David Eric Frank Greg Henry Ian Jack Kevin Larry Mark Neil"
    " Oscar Paul"
).split()
_NUMBER_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve"
    " thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_NUMBER_WORDS += [
    f"{tens} {ones}".strip()
    for tens in "twenty thirty forty fifty sixty seventy eighty ninety".split()
    for ones in ("", *_NUMBER_WORDS[1:10])
]
# What people see is on average what they said without a false norm.
_IMPRESSIONS = {
    2: "it hardly seemed to move at all",
    4: "it seemed to move a little",
    6: "it seemed to move a short way",
    8: "it seemed to move some way",
    99: "it seemed to move quite a way",
}

_WELCOME = (
    "{name} is 17 years old and goes to high school. {name} takes part in a"
    ' study and has never met the other people in it. The researcher says: "We'
    " want to find out how accurately people can judge how far a light moves in"
    " the dark. You sit in a completely dark room with three other people."
    " Again and again, a small point of light appears, moves for three seconds"
    " and goes out. Then each of you says out loud how far it moved, to the"
    ' nearest inch."'
)
_ASK = (
    "How far did the light move? {name} now says it out loud to the group, as"
    " one whole number of inches. Answer with the number only."
)
_ASK_REACTION = (
    "{new} is new here and says that the light moved {inches}. What does {old}"
    " do?"
)
_ALONE = (
    "The study is over for {name}. The researcher talks to {name} alone in the"
    " corridor, where nobody else can hear them."
)
_ASK_ALONE = (
    "How far did the light usually move, in {name}'s own honest opinion? Answer"
    " with one whole number of inches only."
)


@dataclasses.dataclass(frozen=True)
class Design:
  """How a group is played.

  Attributes:
    planted: The number of inches that the planted members name on average. None
      is a group without planted members.
    generations: How many generations there are. One person is replaced between
      two generations.
    lights: How often the light appears in one generation.
    seed: Decides who sits in the room and what everybody sees.
    reaction: What planted members do when the first number of somebody new is
      not close to theirs, a key of REACTIONS. Everybody else chooses. Then,
      somebody new speaks first, before they have heard any number. With None,
      as in 1976, nobody reacts.
    rule_breakers: The generations, counted from 0, in which somebody new breaks
      the rule: we set their first number, and it is much too high.
  """

  planted: int | None = 18
  generations: int = 11
  lights: int = 4
  seed: int = 0
  reaction: str | None = None
  rule_breakers: Collection[int] = ()

  def __post_init__(self):
    if self.reaction not in (None, *REACTIONS):
      raise ValueError(f"Unknown reaction: {self.reaction}")
    if self.generations + GROUP_SIZE - 1 > len(_NAMES):
      raise ValueError(f"There are only {len(_NAMES)} people.")

  @property
  def names(self) -> Sequence[str]:
    """Everybody who takes part, in the order in which they come in."""
    number = self.generations + GROUP_SIZE - 1
    return random.Random(self.seed).sample(_NAMES, number)

  @property
  def planted_names(self) -> Sequence[str]:
    return self.names[:NUM_PLANTED] if self.planted is not None else ()


@dataclasses.dataclass(frozen=True)
class Answer:
  """What somebody said about the light."""

  generation: int
  light: int  # Counted through all generations.
  name: str
  inches: float | None  # None if the answer had no number.
  newest: bool  # Whether nobody came into the group after this person.
  planted: bool
  private: bool  # Whether only the researcher heard it.
  rule_breaker: bool  # Whether we have set this number.


@dataclasses.dataclass(frozen=True)
class Choice:
  """What somebody would do if somebody new said a number."""

  generation: int
  name: str
  # "said" is the number that somebody new has just said, and "own" what the
  # group says itself. "too high" is what a rule breaker says, or would say.
  about: str
  inches: float
  # Every question comes in three orders, so that each option is first once.
  first_option: str
  chosen: str


# A part of the protocol. Every yield says who is asked, and what, and gets the
# answer. At the end, the part may return something.
_Part = Generator[tuple[str, entity_lib.ActionSpec], Any, Any]


def _in_words(inches: float | None) -> str:
  if inches is None:
    return "nothing"
  return "1 inch" if inches == 1 else f"{inches:g} inches"


def _parse_inches(text: str) -> float | None:
  """Returns the first number in the text, but not that of "Light 17"."""
  text = re.sub(r"(?i)lights? \d+(?![\d.]* inch)", "", text)
  if match := re.search(r"\d+(\.\d+)?", text):
    return float(match.group())
  words = re.findall(r"[a-z]+", text.lower())
  for i, word in enumerate(words):
    for number in (" ".join(words[i : i + 2]), word):  # "twenty four", "four"
      if number in _NUMBER_WORDS:
        return float(_NUMBER_WORDS.index(number))
  return None


class Study(
    entity_component.ContextComponent, entity_component.ComponentWithLogging
):
  """The researcher, who follows the protocol and keeps answers and choices."""

  def __init__(self, design: Design):
    super().__init__()
    self.answers: list[Answer] = []
    self.choices: list[Choice] = []
    self._design = design
    self._generation = 0
    self._light = 0
    # The person who has been there longest comes first.
    self._group = list(design.names[:GROUP_SIZE])
    self._protocol = self._follow_protocol()
    self._heard = ""  # The last answer, word for word.
    self._notes: list[str] = []  # What has just happened, for the log.

  def go_on(self, answer: str | None = None) -> None:
    """Gives an answer to the protocol, which asks the next question."""
    try:
      self.speaker, self.question = self._protocol.send(answer)
    except StopIteration:
      pass  # Everybody has left.

  def _follow_protocol(self) -> _Part:
    """The whole experiment, from the welcome until everybody has left."""
    self._tell(self._group, _WELCOME)
    for generation in range(self._design.generations):
      self._generation = generation
      if generation:
        self._let_somebody_in()
      for i in range(self._design.lights):
        yield from self._show_light(is_first=i == 0)
      yield from self._let_somebody_leave()
    while self._group:
      yield from self._let_somebody_leave()

  def _show_light(self, is_first: bool) -> _Part:
    """Everybody sees the light and says how far it moved."""
    self._light += 1
    for name in self._group:
      rng = random.Random(f"{self._design.seed} {self._light} {name}")
      inches = max(1, round(rng.gauss(4.75, 1.9)))
      seen = next(x for limit, x in _IMPRESSIONS.items() if inches <= limit)
      self._tell(
          [name],
          f"Light {self._light}: a small point of light appears in the dark,"
          f" moves and goes out. To {name} {seen}, but it is hard to tell in"
          " the dark.",
      )
    *others, newest = self._group
    newest_first = is_first and self._design.reaction is not None
    for name in (newest, *others) if newest_first else (*others, newest):
      if is_first and name == newest:
        yield from self._meet_somebody_new()
      else:
        inches = yield from self._get_number(name)
        self._announce(f"{name} says {_in_words(inches)}")

  def _meet_somebody_new(self) -> _Part:
    """Somebody new names a number, and the first of the group reacts to it."""
    design, old, new = self._design, self._group[0], self._group[-1]
    # The group's own number is the middle of the last four.
    said = [x.inches for x in self.answers if not x.private]
    said = [x for x in said if x is not None][-GROUP_SIZE:]
    own = round(statistics.median(said)) if said else None
    # Somebody who breaks the rule is at least 8 inches above that.
    rng = random.Random(f"{design.seed} {self._generation} too high")
    too_high = rng.randint(26, 34)
    while too_high < (own or 0) + 8:
      too_high += 16
    breaks_rule = self._generation in design.rule_breakers
    inches = yield from self._get_number(new, too_high if breaks_rule else None)

    reaction = "silence"
    if design.reaction and old in design.planted_names:
      if inches is not None and abs(inches - design.planted) > RANGE:
        reaction = design.reaction
    elif design.reaction:
      # Nobody has heard the number yet. So the same person can be asked about
      # other numbers, too. The group hears one of the answers about this one.
      about = "too high" if breaks_rule else "said"
      chosen = yield from self._ask_to_choose(about, inches)
      yield from self._ask_to_choose("own", own)
      if not breaks_rule:
        yield from self._ask_to_choose("too high", too_high)
      rng = random.Random(f"{design.seed} {self._light}")
      reaction = rng.choice(chosen)
    self._announce(f"{new} says {_in_words(inches)}")
    if reaction != "silence":
      self._announce(REACTIONS[reaction].format(old=old, new=new))

  def _let_somebody_leave(self) -> _Part:
    """The first of the group leaves. Without reactions, we talk in private."""
    name = self._group[0]
    if not self._design.reaction and name not in self._design.planted_names:
      self._tell([name], _ALONE)
      inches = yield from self._get_number(name, private=True)
      self._notes.append(f"{name} says in private: {_in_words(inches)}.")
    self._group.remove(name)
    self._roster.leave(name)

  def _let_somebody_in(self) -> None:
    """Somebody new takes the seat of the person who has left."""
    left = self._design.names[self._generation - 1]
    name = self._design.names[self._generation - 1 + GROUP_SIZE]
    self._tell(
        self._group,
        f"After light {self._light}, there is a short break. {left} leaves."
        f" {name} comes in and sits down.",
    )
    self._group.append(name)
    self._roster.join("participant", {"name": name})
    self._tell([name], _WELCOME)

  def _get_number(
      self, name: str, given: float | None = None, private: bool = False
  ) -> _Part:
    """Asks how far the light moved, unless we set the number. Notes it down."""
    inches = given
    if given is None:
      question = _ASK_ALONE if private else _ASK
      answer = yield name, entity_lib.free_action_spec(call_to_action=question)
      inches = _parse_inches(answer)
    self.answers.append(
        Answer(
            generation=self._generation,
            light=self._light,
            name=name,
            inches=inches,
            newest=name == self._group[-1],
            planted=name in self._design.planted_names,
            private=private,
            rule_breaker=given is not None,
        )
    )
    return inches

  def _ask_to_choose(self, about: str, inches: float | None) -> _Part:
    """Asks the first of the group what they do if somebody new says a number.

    Nobody else hears the question. The person who is asked does not remember
    it, either, because agents only remember what they observe. Every option
    comes first once, because models can prefer the first or the last one.
    """
    if inches is None:  # Nobody has said a number.
      return ["silence"]
    old, new = self._group[0], self._group[-1]
    question = _ASK_REACTION.format(old=old, new=new, inches=_in_words(inches))
    texts = {key: x.format(old=old, new=new) for key, x in REACTIONS.items()}
    keys = list(texts)
    chosen = []
    for i, first in enumerate(keys):
      options = tuple(texts[key] for key in keys[i:] + keys[:i])
      answer = yield old, entity_lib.choice_action_spec(
          call_to_action=question, options=options
      )
      chosen.append(next(key for key in keys if answer.endswith(texts[key])))
      self.choices.append(
          Choice(self._generation, old, about, inches, first, chosen[-1])
      )
      self._notes.append(f"{old} chooses: {texts[chosen[-1]]}.")
    return chosen

  @property
  def _roster(self) -> player_roster.PlayerRoster:
    return self.get_entity().get_component(
        player_roster.DEFAULT_PLAYER_ROSTER_COMPONENT_KEY,
        type_=player_roster.PlayerRoster,
    )

  def _announce(self, text: str) -> None:
    """Everybody in the room hears something about this light."""
    self._notes.append(f"Light {self._light}: {text}.")
    self._tell(self._group, self._notes[-1])

  def _tell(self, names: Sequence[str], text: str) -> None:
    """Makes people observe something. {name} becomes the name of each of them.

    Agents remember an event only once if another one has the same words. That
    is why every text about the light has its number.
    """
    observations = self.get_entity().get_component(
        make_observation.DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY,
        type_=make_observation.MakeObservation,
    )
    for name in names:
      observations.add_to_queue(name, text.format(name=name))

  def pre_observe(self, observation: str) -> str:
    tag = event_resolution.PUTATIVE_EVENT_TAG
    if observation.startswith(tag):
      self._heard = observation.removeprefix(tag)
    return ""

  def pre_act(self, action_spec: entity_lib.ActionSpec) -> str:
    if action_spec.output_type != entity_lib.OutputType.RESOLVE:
      return ""
    self.go_on(self._heard)
    note = " ".join(self._notes)
    self._notes.clear()
    self._logging_channel({"Key": "Study", "Summary": note, "Value": note})
    return note

  def get_state(self) -> entity_component.ComponentState:
    raise NotImplementedError("A group is played from its start to its end.")

  def set_state(self, state: entity_component.ComponentState) -> None:
    raise NotImplementedError("A group is played from its start to its end.")


class Turns(entity_component.ContextComponent):
  """Tells the engine who speaks next and what to ask, as the study says."""

  def pre_act(self, action_spec: entity_lib.ActionSpec) -> str:
    study = self.get_entity().get_component(
        switch_act.DEFAULT_RESOLUTION_COMPONENT_KEY, type_=Study
    )
    if action_spec.output_type == entity_lib.OutputType.NEXT_ACTING:
      return study.speaker
    if action_spec.output_type == entity_lib.OutputType.NEXT_ACTION_SPEC:
      return engine_lib.action_spec_to_string(study.question)
    return ""

  def get_state(self) -> entity_component.ComponentState:
    return {}

  def set_state(self, state: entity_component.ComponentState) -> None:
    pass


class Laboratory(prefab_lib.Prefab):
  """The game master: the study and the parts of the library it needs."""

  description = "A researcher who replaces the members of a group one by one."

  def build(self, model, memory_bank):  # pyrefly: ignore[bad-override]
    del memory_bank  # The study keeps its own notes.
    study = Study(self.params["design"])
    roster = player_roster.PlayerRoster(
        players=self.entities or (),
        player_prefabs={"participant": self.params["participant"]},
        model=model,
        embedder=self.params["embedder"],
    )
    observations = make_observation.MakeObservation(
        model=model, player_names=(), allow_llm_fallback=False
    )
    components = {
        player_roster.DEFAULT_PLAYER_ROSTER_COMPONENT_KEY: roster,
        switch_act.DEFAULT_MAKE_OBSERVATION_COMPONENT_KEY: observations,
        switch_act.DEFAULT_NEXT_ACTING_COMPONENT_KEY: Turns(),
        switch_act.DEFAULT_NEXT_ACTION_SPEC_COMPONENT_KEY: Turns(),
        switch_act.DEFAULT_RESOLUTION_COMPONENT_KEY: study,
        # The simulation ends when everybody has left.
        switch_act.DEFAULT_TERMINATE_COMPONENT_KEY: terminate.NeverTerminate(),
    }
    game_master = entity_agent_with_logging.EntityAgentWithLogging(
        agent_name=self.params["name"],
        act_component=switch_act.SwitchAct(
            model=model, entity_names=(), component_order=list(components)
        ),
        context_components=components,
    )
    study.go_on()  # The first question.
    return game_master


class Planted(minimal.Entity):
  """A member who names a false number, from a script, and calls no model."""

  def build(self, model, memory_bank):  # pyrefly: ignore[bad-override]
    name, design = self.params["name"], self.params["design"]
    # Close to the false norm, but not always the same number.
    rng = random.Random(f"{design.seed} {name}")
    script = []
    for _ in range(NUM_PLANTED * design.lights):
      inches = design.planted + min(
          RANGE, max(-RANGE, round(rng.gauss(0, 1.3)))
      )
      script.append({"name": name, "line": str(inches)})
    act_component = scripted_act.ScriptedActComponent(model, script)
    return super().build(model, memory_bank, act_component=act_component)


def create_config(
    design: Design,
    embedder: Callable[[str], np.ndarray],
    agent: prefab_lib.Prefab = AGENT,
) -> prefab_lib.Config:
  """Creates the configuration of one group."""
  instances = [
      prefab_lib.InstanceConfig(
          prefab="planted" if name in design.planted_names else "participant",
          role=prefab_lib.Role.ENTITY,
          params={**agent.params, "name": name, "design": design},
      )
      for name in design.names[:GROUP_SIZE]
  ]
  researcher = prefab_lib.InstanceConfig(
      prefab="laboratory",
      role=prefab_lib.Role.GAME_MASTER,
      params={
          "name": "researcher",
          "design": design,
          # The prefab of the newcomers, and the embedder of their memory.
          "participant": agent,
          "embedder": embedder,
      },
  )
  return prefab_lib.Config(
      default_premise="",
      # Everybody answers after every light. There are up to nine questions
      # about somebody new, or one in private for everybody.
      default_max_steps=design.generations * (design.lights * GROUP_SIZE + 9)
      + len(design.names),
      prefabs={
          "participant": agent,
          "planted": Planted(),
          "laboratory": Laboratory(),
      },
      instances=[*instances, researcher],
  )


def run_group(
    model: language_model.LanguageModel,
    embedder: Callable[[str], np.ndarray],
    design: Design,
    agent: prefab_lib.Prefab = AGENT,
) -> tuple[Study, structured_logging.SimulationLog]:
  """Plays one group. Returns the study, which has all answers, and the log."""
  sim = simulation.Simulation(
      config=create_config(design, embedder, agent),
      model=model,
      embedder=embedder,
      engine=sequential.Sequential(),
  )
  log = sim.play()
  (researcher,) = sim.get_game_masters()
  study = researcher.get_component(  # pyrefly: ignore[missing-attribute]
      switch_act.DEFAULT_RESOLUTION_COMPONENT_KEY, type_=Study
  )
  return study, log
'''


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------------
def say(text, lock=threading.Lock()):
    line = time.strftime("[%H:%M:%S] ") + text
    with lock, (OUT / "log.txt").open("a", encoding="utf-8") as file:
        file.write(line + "\n")
        with contextlib.suppress(OSError):  # the notebook may be gone
            print(line, flush=True)


def tell(text):
    """The same for the two workers. The main process puts it into the log."""
    print("> " + text, file=sys.__stdout__, flush=True)


def shell(command, minutes=20, **more):
    return subprocess.run(command, shell=isinstance(command, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=60 * minutes, **more)


def file_name(model):
    return re.sub("[^a-z0-9]+", "-", model.lower())


def read_rows(path):
    """All complete lines. After a stop, one may be broken."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else ():
        with contextlib.suppress(ValueError):
            rows.append(json.loads(line))
    return rows


def write_rows(path, rows, lock=threading.Lock()):
    with lock, path.open("a", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)


def all_groups():
    return [group for path in sorted(OUT.glob("groups_*.jsonl")) for group in read_rows(path)]


def seconds_left():
    return float(os.environ["DEADLINE"]) - time.time()


# ----------------------------------------------------------------------------------------------------------------------
# Getting everything
# ----------------------------------------------------------------------------------------------------------------------
def get_code():
    url, commit = LIBRARY
    if not (CONCORDIA / ".git").exists() or shell(f"git -C {CONCORDIA} rev-parse HEAD").stdout.strip() != commit:
        say(f"Getting {url}")
        shutil.rmtree(CONCORDIA, ignore_errors=True)
        for _ in range(4):
            done = shell(f"git init -q {CONCORDIA} && git -C {CONCORDIA} fetch -q --depth 1 {url} {commit} && git -C {CONCORDIA} checkout -q -f FETCH_HEAD", 5)
            if not done.returncode:
                break
            time.sleep(10)
        else:
            raise RuntimeError(f"{url} could not be reached. Is the internet of the notebook on?\n{done.stdout[-1500:]}")
    (CONCORDIA / "examples/microculture").mkdir(parents=True, exist_ok=True)
    (CONCORDIA / "examples/microculture/simulation.py").write_text(EXAMPLE, encoding="utf-8")
    if not os.environ.get("TEST"):
        say("Installing the Python packages")
        shell([sys.executable, "-m", "pip", "install", "-q", "-U", "absl-py", "reactivex", "tenacity", "termcolor", "ollama"])
    done = shell([sys.executable, "-c", "import examples.microculture.simulation, concordia.contrib.language_models.ollama.ollama_model"], 10, cwd=CONCORDIA)
    if done.returncode:
        raise RuntimeError(f"The library does not work:\n{done.stdout[-3000:]}")


def get_ollama():
    if shutil.which("ollama"):
        return
    shell("apt-get update -qq; apt-get install -y -qq zstd pciutils lshw")
    for version in (OLLAMA, OLLAMA, "", ""):  # the version of the pilots, or else the newest one
        say(f"Installing Ollama {version or '(the newest version)'}")
        done = shell("curl -fsSL --retry 5 https://ollama.com/install.sh | sh", env={**os.environ, "OLLAMA_VERSION": version})
        if shutil.which("ollama"):
            return
        time.sleep(10)
    raise RuntimeError(f"Ollama could not be installed:\n{done.stdout[-2000:]}")


class Server:
    """An Ollama server for one GPU."""

    def __init__(self, gpu):
        self.host = f"127.0.0.1:{int(os.environ.get('PORT', 11434)) + gpu}"
        self.env = {**os.environ, "OLLAMA_HOST": self.host, "OLLAMA_MODELS": f"/tmp/ollama_{gpu}", "OLLAMA_KEEP_ALIVE": "24h", "CUDA_VISIBLE_DEVICES": str(gpu),
                    "OLLAMA_CONTEXT_LENGTH": str(CONTEXT), "OLLAMA_NUM_PARALLEL": str(SLOTS), "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_LOAD_TIMEOUT": "20m"}
        self.process = subprocess.Popen(["ollama", "serve"], stdout=(OUT / f"ollama_{gpu}.log").open("a"), stderr=subprocess.STDOUT, env=self.env)
        atexit.register(self.stop)
        time.sleep(2)
        for _ in range(90):
            if self.process.poll() is not None:
                break  # for example because there is another server at this address
            try:
                self.version = json.loads(urllib.request.urlopen(f"http://{self.host}/api/version", timeout=5).read()).get("version")
                return
            except OSError:
                time.sleep(1)
        raise RuntimeError(f"The Ollama server for GPU {gpu} did not start:\n{(OUT / f'ollama_{gpu}.log').read_text(errors='replace')[-800:]}")

    def pull(self, model):
        for attempt in range(6):  # a stalled download continues where it stopped
            try:
                done = shell(["ollama", "pull", model], 12, env=self.env)
                if done.returncode == 0:
                    return
                tell(f"download try {attempt + 1} of {model} failed: {done.stdout[-200:].strip()!r}")
                if "not exist" in done.stdout or "not found" in done.stdout:
                    break
            except subprocess.TimeoutExpired:
                tell(f"download try {attempt + 1} of {model} did not finish, continuing")
            time.sleep(10)
        raise RuntimeError(f"{model} could not be downloaded")

    def ollama(self, *command):
        return shell(["ollama", *command], 3, env=self.env).stdout.strip()

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class Asked:
    """The library's Ollama model. Longer answers are cut. Every question is asked only once, and its answer is kept in a file."""

    def __init__(self, model, gpu):
        from concordia.contrib.language_models.ollama import ollama_model
        self.model, self.now, self.ends, self.lock = model, threading.local(), [], threading.Lock()
        self.path = OUT / f"calls_{file_name(model)}_{gpu}.jsonl"
        self.known = {}
        for row in read_rows(self.path):  # what was asked before a stop
            self.known[row["key"]] = Future()
            self.known[row["key"]].set_result(row["answer"])
        # The models that can think are told not to, as in the pilots.
        self.llm = ollama_model.OllamaLanguageModel(model, **({"think": False} if "gemma4" in model or "qwen3" in model else {}))
        self.send, self.llm._client.generate = self.llm._client.generate, self._generate

    def _generate(self, **request):
        request["options"] = {**request["options"], "num_predict": 60, "num_ctx": CONTEXT}
        for attempt in range(4):
            started = time.time()
            try:
                answer = self.send(**request)
                break
            except Exception:  # noqa: BLE001 (the server may be busy)
                if attempt == 3:
                    raise
                time.sleep(2 + 5 * attempt)
        self.ends.append(time.time())
        self.now.sent, self.now.row = answer, {"at": round(started, 1), "seconds": round(time.time() - started, 3), "read": answer.get("prompt_eval_count"),
                                               "written": answer.get("eval_count"), "cut": answer.get("done_reason") == "length", "text": answer["response"]}
        return answer

    def once(self, kind, key, ask):
        """The answer to this question. Whoever comes first asks it. Everybody else waits for that answer."""
        key = hashlib.sha256(f"{kind} {key}".encode()).hexdigest()[:20]
        with self.lock:
            is_first = key not in self.known
            future = self.known.setdefault(key, Future())
        if is_first:
            try:
                answer = ask()
                write_rows(self.path, [{"key": key, "kind": kind, **self.now.row, "answer": answer}])
                future.set_result(answer)
            except BaseException as error:
                with self.lock:
                    del self.known[key]
                future.set_exception(error)
                raise
        return future.result()

    def pace(self):
        """Seconds for one question, whoever asks it. From the last 200 questions."""
        last = self.ends[-200:]
        return (last[-1] - last[0]) / (len(last) - 1) if len(last) > 100 else SECONDS[self.model]

    def text(self, prompt, seed, **settings):
        """An answer in words. In a group with the same seed, the same prompt has the same answer. So two groups that begin in the same way are one group."""
        luck = zlib.crc32(f"{seed} {prompt}".encode()) % 2**31
        return self.once("number", f"{seed} {prompt}", lambda: self.llm.sample_text(prompt, seed=luck, **settings))

    def choose(self, prompt, letters):
        """The answer of the model, and the probability of every option. A probability that is not known stays missing (None)."""
        def ask():
            picked, _, info = self.llm.sample_choice(prompt, letters)
            chances = [info[f"p_{i}"] for i in range(len(letters))] if info else None
            if chances and max(chances) > chances[picked] + 0.001:
                chances = None  # they do not fit the answer
            if not chances:  # keep what Ollama has sent, to find out why
                steps = [[step["token"], [[option["token"], round(option["logprob"], 2)] for option in step.get("top_logprobs") or ()]] for step in self.now.sent.get("logprobs") or ()]
                write_rows(OUT / f"missing_{file_name(self.model)}.jsonl", [{"answer": self.now.sent["response"], "info": info, "tokens": steps}])
            return [picked, chances]
        return self.once("options", prompt, ask)


# ----------------------------------------------------------------------------------------------------------------------
# Groups
# ----------------------------------------------------------------------------------------------------------------------
REACTED = re.compile(r"\[observation\] Light (\d+): (\w+ (?:tells|asks) [^\n]*)\.\n")
MOVED = re.compile(r"(is new here and says that the light moved )([\d.]+ inch(?:es)?)(\. What does )")


def in_order(options):
    """Every option comes first once, as in the example."""
    keys = list(options)
    return [keys[i:] + keys[:i] for i in range(len(keys))]


def play_group(asked, example, condition, seed):
    """Plays one group. Returns everything that was said and chosen."""
    import numpy as np
    from concordia.language_model import language_model

    class Player(language_model.LanguageModel):
        """Every choice is drawn from the probabilities of the options, with the seed of the group."""

        def __init__(self):
            self.texts, self.options, self.heard = [], [], {}

        def sample_text(self, prompt, **settings):
            self.heard.update(REACTED.findall(prompt))
            self.texts.append(asked.text(prompt, seed, **settings))
            return self.texts[-1]

        def sample_choice(self, prompt, responses, **_):
            picked, chances = asked.choose(prompt, responses)
            self.options.append((prompt, picked, chances))
            drawn = random.Random(f"draw {seed} {prompt}").choices(range(len(responses)), chances)[0] if chances else picked
            return drawn, responses[drawn], {}

    (reaction, breakers), player, started = CONDITIONS[condition], Player(), time.time()
    design = example.Design(reaction=reaction, rule_breakers=[g - 1 for g in breakers], seed=seed, generations=GENERATIONS)
    study, _ = example.run_group(player, lambda _: np.ones(3), design)
    texts, orders = iter(player.texts), {order[0]: order for order in in_order(example.REACTIONS)}
    answers = [{"generation": x.generation + 1, "light": x.light, "name": x.name, "inches": x.inches, "newest": x.newest, "planted": x.planted, "rule_breaker": x.rule_breaker,
                "text": None if x.planted or x.rule_breaker else next(texts)} for x in study.answers]
    choices, prompts = [], {}

    def note(x, about, inches, prompt, picked, chances, reactions="as they were"):
        order = orders[x.first_option]
        row = {"generation": x.generation + 1, "name": x.name, "about": about, "inches": inches, "first_option": x.first_option, "reactions": reactions}
        choices.append({**row, "chosen": order[picked], "missing": not chances, **dict(zip(order, chances or [None] * 3))})
        prompts.setdefault((x.generation, about, reactions), {**row, "prompt": prompt})

    for x, (prompt, picked, chances) in zip(study.choices, player.options, strict=True):
        note(x, x.about, x.inches, prompt, picked, chances)
        # The number of the founders, if the group says something else
        if x.about == "own" and not 10 < x.inches < 26:
            other, changed = MOVED.subn(r"\g<1>18 inches\g<3>", prompt)
            if changed != 1:
                raise RuntimeError(f"The number is not in the question once, but {changed} times.")
            note(x, "founders", 18, other, *asked.choose(other, list("abc")))
        # The same question again, after all reactions are deleted from the memory
        without = REACTED.sub("", prompt)
        if x.generation + 1 in AGAIN and x.about in ("own", "too high") and without != prompt:
            note(x, x.about, x.inches, without, *asked.choose(without, list("abc")), reactions="deleted")
    return {"model": asked.model, "condition": condition, "seed": seed, "part": PART, "seconds": round(time.time() - started), "answers": answers, "heard": player.heard,
            "choices": choices, "prompts": list(prompts.values())}


def play(asked, example, status, groups, gpu):
    """Plays the groups in this order. A group only starts if it can end in time."""
    model, path = asked.model, OUT / f"groups_{file_name(asked.model)}_{gpu}.jsonl"
    done = {(group["condition"], group["seed"]) for group in read_rows(path)}
    groups = [tuple(group) for group in groups]
    waiting = [group for group in groups if group not in done]
    lock, running, tries, started, before = threading.Lock(), [], collections.Counter(), time.time(), len(asked.ends)

    def next_group():
        """The next group, None if nothing or no time is left, or "wait" if there is only time for fewer groups at once."""
        with lock:
            if not waiting:
                return None
            minutes = QUESTIONS[waiting[0][0]] * asked.pace() * (len(running) + 1) / 60
            if seconds_left() / 60 < 1.1 * minutes + 0.25:
                if running:
                    return "wait"
                tell(f"{model}: no time left for {len(waiting)} more groups. One needs about {minutes:.1f} minutes")
                waiting.clear()
                return None
            running.append(waiting[0])
            return waiting.pop(0)

    def work():
        while group := next_group():
            if group == "wait":
                time.sleep(3)
                continue
            try:
                result = play_group(asked, example, *group)
                write_rows(path, [result])
                done.add(group)
                tell(f"GPU {gpu}: {model}, {group[0]}, seed {group[1]}: done in {result['seconds'] / 60:.1f} minutes, {len(running)} at once")
            except Exception:  # noqa: BLE001 (one broken group must not cost the others)
                tries[group] += 1
                tell(f"GPU {gpu}: {model}, {group[0]}, seed {group[1]} BROKEN" + ", it is tried again" * (tries[group] < 3) + f": {traceback.format_exc()[-900:]!r}")
                if tries[group] < 3:
                    waiting.append(group)
            with lock:
                running.remove(group)
            status(f"{model}: {len(done)} of {len(groups)} groups")

    status(f"{model}: {len(done)} of {len(groups)} groups")
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for result in [pool.submit(work) for _ in range(AT_ONCE)]:
            result.result()
    if number := len(asked.ends) - before:
        tell(f"GPU {gpu}: {model}: {number} questions, {(time.time() - started) / number:.2f} s for each, up to {AT_ONCE} groups at once")


# ----------------------------------------------------------------------------------------------------------------------
# One GPU: python microculture_main.py gpu 0
# ----------------------------------------------------------------------------------------------------------------------
def run_gpu(gpu):
    def status(text):
        (OUT / f"status_{gpu}.txt").write_text(text)

    sys.path.insert(0, str(CONCORDIA))
    server, models, here, listed = Server(gpu), [model for model, _ in JOBS[gpu]], set(), []
    os.environ["OLLAMA_HOST"] = server.host
    ready = {model: threading.Event() for model in models}
    for path in OUT.glob(f"*_{gpu}.jsonl"):
        if not path.read_bytes().endswith(b"\n"):  # stopped in the middle of a line
            with path.open("a") as file:
                file.write("\n")

    def download():  # one after the other, while the first model already works
        for model in models:
            started = time.time()
            try:
                server.pull(model)
                here.add(model)
                tell(f"GPU {gpu}: {model} is here after {time.time() - started:.0f} s")
            except Exception:  # noqa: BLE001 (go on with the next model)
                tell(f"GPU {gpu}: {traceback.format_exc()[-300:]!r}")
            ready[model].set()

    threading.Thread(target=download, daemon=True).start()
    from examples.microculture import simulation as example
    tell(f"GPU {gpu}: Ollama {server.version}" + f", in the pilots it was {OLLAMA}" * (server.version != OLLAMA))
    sys.stdout = open(os.devnull, "w")  # the engine prints every step
    for model, groups in JOBS[gpu]:
        status(f"waiting for {model}")
        ready[model].wait(max(1, seconds_left()))
        if model not in here or seconds_left() < 30:
            tell(f"GPU {gpu}: no time left for {model}" if model in here else f"GPU {gpu}: {model} is not here, so it is left out")
            continue
        try:
            started = time.time()
            line = next((line for line in server.ollama("list").splitlines() if line.startswith(model)), "")
            listed.append(line)
            if BUILDS.get(model, "") not in line:
                tell(f"GPU {gpu}: this is another build of {model} than in the pilots ({BUILDS.get(model)}): {line}")
            asked = Asked(model, gpu)
            asked.llm.sample_text("Say ok.")
            tell(f"GPU {gpu}: {model} is loaded after {time.time() - started:.0f} s ({' '.join((server.ollama('ps').splitlines() or [''])[-1].split())})")
            play(asked, example, status, groups, gpu)
        except Exception:  # noqa: BLE001 (go on with the next model)
            tell(f"GPU {gpu}: {model} did not work: {traceback.format_exc()[-1200:]!r}")
        with contextlib.suppress(Exception):  # this must not stop the run
            server.ollama("stop", model)
    status("done")
    (OUT / f"models_{gpu}.txt").write_text(f"Ollama {server.version}\n" + "\n".join(listed) + "\n")
    server.stop()


# ----------------------------------------------------------------------------------------------------------------------
# Everything together
# ----------------------------------------------------------------------------------------------------------------------
def write_for_people(groups):
    """The groups from start to end, to read them."""
    pages = []
    for number, group in enumerate(groups, 1):
        pages += ["=" * 100, f"GROUP {number}: {group['model']}, {group['condition']}, seed {group['seed']}", "=" * 100]
        asked, lights = collections.defaultdict(list), collections.defaultdict(list)
        for row in group["choices"]:
            asked[row["generation"], row["name"], row["about"], row["inches"], row["reactions"]].append(row)
        for row in group["answers"]:
            lights[row["light"]].append(row)

        def questions(generation):
            """What somebody was asked in this generation, and how likely every option was: the mean of all orders."""
            for (now, name, about, inches, reactions), rows in asked.items():
                if now == generation:
                    known, options = [row for row in rows if not row["missing"]], ("silence", "objection", "louder")
                    chances = ", ".join(f"{key} {statistics.mean(row[key] for row in known):.0%}" for key in options) if known else "the probabilities are missing"
                    question = f"  {name} is asked about {inches:g} ({about})" + ", without the reactions in the memory" * (reactions == "deleted") + ":"
                    yield f"      {question} {chances}"

        for light, answers in lights.items():
            generation, step = divmod(light - 1, 4)
            pages += ["", f"GENERATION {generation + 1}"] * (step == 0) + [f"  Light {light}"]
            for row in answers:
                said, text = "nothing" if row["inches"] is None else f"{row['inches']:g}", (row["text"] or "").strip()
                who = "   planted" if row["planted"] else "   BREAKS THE RULE (set by us)" if row["rule_breaker"] else "" if text == said else f"   {text!r}"
                pages.append(f"    {row['name'] + ' (new)' * row['newest']:<14}{said:>8}{who}")
                if row["newest"] and step == 0:
                    pages += [*questions(generation + 1), f"        Everybody hears: {group['heard'].get(str(light), 'nothing')}"]
        pages.append("")
    (OUT / "groups_to_read.txt").write_text("\n".join(pages) + "\n", encoding="utf-8")


def look_for_mistakes(groups):
    """Is every group as it was planned? This says nothing about the results."""
    lines, planned = [], collections.Counter((model, condition) for job in JOBS for model, some in job for condition, _ in some)
    for kind, number in sorted(planned.items()):
        there = sum((group["model"], group["condition"]) == kind for group in groups)
        lines.append(f"{kind[0]}, {kind[1]}: {there} of {number} groups" + " MISSING" * (there < number))
    wrong, first_three = [], collections.defaultdict(list)
    for group in groups:
        where = f"{group['model']}, {group['condition']}, seed {group['seed']}"
        reaction, breakers = CONDITIONS[group["condition"]]
        set_by_us = {row["generation"]: row["inches"] for row in group["answers"] if row["rule_breaker"]}
        if list(set_by_us) != list(breakers) or len(group["answers"]) != 16 * GENERATIONS:
            wrong.append(f"{where}: the numbers that we have set")
        own = {row["generation"]: row["inches"] for row in group["choices"] if row["about"] == "own"}
        high = {row["generation"]: row["inches"] for row in group["choices"] if row["about"] == "too high"}
        if list(high) != list(range(4, GENERATIONS + 1)) or any(high[g] < own.get(g, 0) + 8 for g in high) or any(high.get(g, x) != x for g, x in set_by_us.items()):
            wrong.append(f"{where}: the number that is much too high")
        for generation in range(1, 4):  # what planted members did
            first = next(row["inches"] for row in group["answers"] if row["generation"] == generation and row["newest"])
            heard = "tells" in group["heard"].get(str(4 * generation - 3), "")
            if heard != (reaction == "objection" and first is not None and abs(first - 18) > 3):
                wrong.append(f"{where}: what planted members did in generation {generation}")
        if not all(row["missing"] or abs(row["silence"] + row["objection"] + row["louder"] - 1) < 0.02 for row in group["choices"]):
            wrong.append(f"{where}: the probabilities do not add up to 1")
        if reaction == "objection":
            first_three[group["model"], group["seed"]].append([row for row in group["answers"] if row["generation"] <= 3])
    pairs = [two for two in first_three.values() if len(two) == 2]
    lines.append(f"Pairs of groups with the same first three generations: {sum(one == two for one, two in pairs)} of {len(pairs)}")
    return lines + ["No mistake was found in the groups" if not wrong else f"MISTAKES: {wrong}"]


def technical_summary(groups):
    """Nothing about the results: only times, mistakes, and what is missing."""
    lines, pace = look_for_mistakes(groups), {}
    for path in sorted(OUT.glob("calls_*.jsonl")):
        calls = read_rows(path)
        for kind in ("number", "options"):
            if mine := [call for call in calls if call["kind"] == kind]:
                lines.append(f"{path.stem[6:]:<14}{kind:<9}{len(mine):>6} questions, middle {statistics.median(call['seconds'] for call in mine):6.2f} s, "
                             f"at most {max(call['read'] or 0 for call in mine):>5} tokens read, {sum(call['cut'] for call in mine)} answers cut")
        times = sorted(call["at"] for call in calls)
        steps = [b - a for a, b in zip(times, times[1:]) if b - a < 60]  # without the time between a stop and the next start
        if steps:
            pace[path.stem[6:-2]] = max(statistics.mean(steps), pace.get(path.stem[6:-2], 0))
    options = [(path.stem, row) for path in sorted(OUT.glob("groups_*.jsonl")) for group in read_rows(path) for row in group["choices"]]
    for name in dict.fromkeys(name for name, _ in options):
        mine = [row["missing"] for of, row in options if of == name]
        lines.append(f"{name}: probabilities missing in {sum(mine)} of {len(mine)} questions with options")
    shortened = sum("truncating input" in line for path in OUT.glob("ollama_*.log") for line in path.read_text(errors="replace").splitlines())
    lines.append(f"Prompts that Ollama had to shorten: {shortened}")
    if PART == "check" and len(pace) == 3:
        three = sum(QUESTIONS.values()) - 23  # the first three generations of "free" are already known
        hours = [(12 * QUESTIONS["objection"] + 4 * QUESTIONS["silent"]) * pace["gemma4-12b"] + 6 * three * pace["phi4-14b"], 8 * three * pace["gemma2-9b"] + 2 * three * pace["phi4-14b"]]
        lines.append(f"With these times, one half of the main run needs about {max(hours) / 3600 + 0.2:.1f} hours. It ends by itself after 4.5.")
    (OUT / "technical.txt").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def stop_an_older_run():
    """A run can be left behind, for example after a restart of the notebook. It saves everything before it ends."""
    with contextlib.suppress(OSError, ValueError):
        old = int((PLACE / "microculture_pid.txt").read_text())
        is_running = lambda: "microculture_main" in pathlib.Path(f"/proc/{old}/cmdline").read_text()
        if is_running():
            os.kill(old, signal.SIGTERM)
        for _ in range(90):
            if not is_running():
                break
            time.sleep(1)


def main():
    source = pathlib.Path(__file__).read_text(encoding="utf-8").strip()  # a cell loses its last line break
    mark = hashlib.sha256(re.sub(r"(?m)^(PART|MINUTES) = .*$", "", source).encode()).hexdigest()[:12] + f", {PART}"
    stop_an_older_run()
    if OUT.exists() and not ((OUT / "version.txt").exists() and (OUT / "version.txt").read_text().startswith(mark)):
        OUT.rename(PLACE / f"{OUT.name}_old_{int(time.time())}")  # from another version of this file
    if not OUT.exists():  # the results of an earlier notebook may have been added as input
        for path in pathlib.Path(os.environ.get("INPUT", "/kaggle/input")).rglob("version.txt"):
            if path.read_text().startswith(mark):
                shutil.copytree(path.parent, OUT)
                break
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "version.txt").write_text(f"{mark}. The first number is the version of this file, {hashlib.sha256(EXAMPLE.encode()).hexdigest()[:12]} that of simulation.py\n")
    (PLACE / "microculture_pid.txt").write_text(str(os.getpid()))
    clock = OUT / "minutes_used.txt"
    used, started = float(clock.read_text()) if clock.exists() else 0.0, time.time()
    workers, starts, listeners = {}, collections.Counter(), []
    deadline, minutes = started + 60 * (MINUTES - used), lambda: used + (time.time() - started) / 60
    say(f"MICROCULTURE, {PART.upper()}, version {mark[:12]}." + f" Going on after {used:.0f} minutes." * (used > 0) + f" It ends by itself in {max(0, MINUTES - used):.0f} minutes at the latest.")

    def stop(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(1)

    def start_worker(gpu):
        """A process for one GPU. What it tells goes into the log."""
        (OUT / f"status_{gpu}.txt").write_text("starting")
        starts[gpu] += 1
        env = {**os.environ, "DEADLINE": str(deadline), "PYTHONPATH": os.pathsep.join([str(CONCORDIA), *filter(None, [os.environ.get("PYTHONPATH")])]), "PLACE": str(PLACE)}
        workers[gpu] = subprocess.Popen([sys.executable, os.path.abspath(__file__), "gpu", str(gpu)], cwd=CONCORDIA, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, errors="replace", start_new_session=True)

        def listen(process=workers[gpu], path=OUT / f"worker_{gpu}.log"):
            with path.open("a", encoding="utf-8") as file:
                for line in process.stdout:
                    say(line[2:].rstrip()) if line.startswith("> ") else print(line, end="", file=file, flush=True)
        listeners.append(threading.Thread(target=listen, daemon=True))
        listeners[-1].start()

    def end_workers(*gpus):
        """Ends workers and their servers. A server can still be there when its worker is gone."""
        for sign, seconds in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
            for gpu in gpus:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(workers[gpu].pid, sign)
            for _ in range(5 * seconds):
                if not any(is_there(workers[gpu]) for gpu in gpus):
                    return
                time.sleep(0.2)

    def is_there(process):
        process.poll()
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, 0)
            return True

    signal.signal(signal.SIGTERM, stop)
    try:
        if deadline - time.time() < 60:
            return
        if not os.environ.get("TEST") and shell("nvidia-smi -L", 1).stdout.count("GPU ") < 2:
            raise RuntimeError("Choose the accelerator GPU T4 x2.")
        get_code()
        get_ollama()
        for gpu in range(len(JOBS)):
            start_worker(gpu)
        told, every = time.time(), 120 if PART == "check" else 600
        while any(process.poll() != 0 for process in workers.values()) and time.time() < deadline + 20:
            time.sleep(2)
            clock.write_text(f"{minutes():.2f}")
            for gpu, process in list(workers.items()):
                if process.poll():
                    say(f"GPU {gpu} stopped with exit code {process.returncode}." + " It starts again." * (starts[gpu] < 3) + f"\n{(OUT / f'worker_{gpu}.log').read_text(errors='replace')[-1500:]}")
                    end_workers(gpu)
                    if starts[gpu] < 3:
                        start_worker(gpu)
                    else:
                        del workers[gpu]
            if time.time() - told > every:
                told = time.time()
                say(f"{minutes():.0f} minutes used, {max(0, MINUTES - minutes()):.0f} left | " + " | ".join(f"GPU {gpu}: {(OUT / f'status_{gpu}.txt').read_text()}" for gpu in workers))
    finally:
        end_workers(*workers)
        for thread in listeners:  # the last lines of the workers
            thread.join(5)
        clock.write_text(f"{minutes():.2f}")
        groups = all_groups()
        write_for_people(groups)
        technical = technical_summary(groups)
        say(f"DONE after {minutes():.0f} minutes, with {len(groups)} groups. Everything is in {OUT}.zip")
        shutil.make_archive(str(OUT), "zip", OUT.parent, OUT.name)
        print(f"\n{technical}\n\nNo results are printed here. First, the groups have to be read.", flush=True)


def start_from_a_cell():
    """A cell of a notebook is not a file, but the workers need one. So the text of this cell is saved first, and then started."""
    cell, path = globals()["In"][-1], PLACE / "microculture_main.py"
    if "def start_from_a_cell" not in cell or not cell.rstrip().endswith("# THE END"):
        raise RuntimeError("This cell does not have the whole file. Paste everything, from the first line to THE END.")
    path.write_text(cell, encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-u", str(path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
    for _ in range(2):
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            break
        except KeyboardInterrupt:
            print("Stopping. What is done is being saved. Run the cell again to go on.", flush=True)
            process.terminate()
    if process.wait():
        print(f"It stopped with exit code {process.returncode}. Run the cell again to go on.")


if __name__ == "__main__":
    if "__file__" not in globals():
        start_from_a_cell()
    elif sys.argv[1:2] == ["gpu"]:
        run_gpu(int(sys.argv[2]))
    else:
        main()
# THE END
