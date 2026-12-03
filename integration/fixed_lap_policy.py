"""One planned stop, with a predetermined dry compound (Python 3.8 compatible)."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class FixedLapPolicy:
    pit_lap: int
    compound: str

    def __post_init__(self):
        if type(self.pit_lap) is not int or self.pit_lap < 1:
            raise ValueError("pit_lap must be a positive integer")
        if not self.compound or self.compound in ("I", "W"):
            raise ValueError("Choose a parameterized dry compound")

    def decide(self, cur_lap: int, tot_no_laps: int,
               is_driving: bool, no_past_tirechanges: int) -> Optional[str]:
        if not 1 <= self.pit_lap < tot_no_laps:
            raise ValueError("The stop needs an in-lap and an out-lap before the race ends")
        if is_driving and no_past_tirechanges == 0 and cur_lap == self.pit_lap:
            return self.compound
        return None


@dataclass(frozen=True)
class PlannedStopsPolicy:
    """Stops on given laps onto given compounds, in order: ((lap, compound), ...). Two-stop label runs."""
    stops: tuple

    def __post_init__(self):
        laps = [lap for lap, _ in self.stops]
        if not self.stops or laps != sorted(set(laps)):
            raise ValueError("Stops need increasing laps")
        for lap, compound in self.stops:
            FixedLapPolicy(lap, compound)          # same checks as a single stop

    @property
    def compound(self) -> str:
        return self.stops[0][1]

    @property
    def compounds(self) -> list:
        return [compound for _, compound in self.stops]

    def decide(self, cur_lap: int, tot_no_laps: int,
               is_driving: bool, no_past_tirechanges: int) -> Optional[str]:
        if self.stops[-1][0] >= tot_no_laps:
            raise ValueError("Every stop needs an in-lap and an out-lap before the race ends")
        if is_driving and no_past_tirechanges < len(self.stops) and cur_lap == self.stops[no_past_tirechanges][0]:
            return self.stops[no_past_tirechanges][1]
        return None


BACKGROUND_VSE = ("realstrategy", "supervised")


def check_background(original_vse, driver: str, own: str = "realstrategy") -> None:
    """The adapted driver must be realstrategy inside TUM's VSE (its decision is replaced anyway; `own` =
    "supervised" when the adapter uses TUM's decision on some laps); the others may keep their real strategy or
    react through TUM's supervised VSE (evaluate_pit_network.py --rivals tum)."""
    kinds = original_vse.vse_pars["vse_type"]
    if kinds.get(driver) != own:
        raise ValueError("The adapted driver must be %s in TUM's VSE" % own)
    if any(kind not in BACKGROUND_VSE for kind in kinds.values()):
        raise ValueError("Background drivers must use realstrategy or supervised")


def set_rivals(pars: dict, driver: str, rivals: str) -> None:
    """rivals "real": every other driver keeps their real strategy (as loaded); "tum": they react through TUM's
    supervised VSE. Call after loading the parameters, before building the Race."""
    if rivals not in ("real", "tum"):
        raise ValueError("rivals must be real or tum")
    if rivals == "tum":
        for other in pars["race_pars"]["participants"]:
            if other != driver:
                pars["vse_pars"]["vse_type"][other] = "supervised"


class FixedLapVSE:
    """Replace one driver's decisions; delegate other drivers to TUM's VSE (realstrategy or supervised).

    Install after Race construction, before simulate_race(). This uses the public
    Race.vse property and requires no changes to LGPL simulator source files.
    """

    def __init__(self, original_vse, driver: str, policy: FixedLapPolicy):
        if original_vse is None:
            raise ValueError("Enable the original VSE before attaching this adapter")
        if any(c not in original_vse.param_dry_compounds for c in getattr(policy, "compounds", [policy.compound])):
            raise ValueError("The fixed compound is not parameterized for this race")
        check_background(original_vse, driver)
        self.original_vse = original_vse
        self.driver = driver
        self.policy = policy
        self.decisions = []

    def __getattr__(self, name):
        return getattr(self.original_vse, name)

    def decide_pitstop(self, **state):
        decisions = list(self.original_vse.decide_pitstop(**state))
        idx = state["driver_initials"].index(self.driver)
        decision = self.policy.decide(
            cur_lap=state["cur_lap"], tot_no_laps=state["tot_no_laps"],
            is_driving=bool(state["bool_driving"][idx]),
            no_past_tirechanges=state["no_past_tirechanges"][idx])
        decisions[idx] = decision
        self.decisions.append({"Lap": state["cur_lap"], "Driver": self.driver,
                               "Pit": decision is not None, "Compound": decision or ""})
        return decisions
