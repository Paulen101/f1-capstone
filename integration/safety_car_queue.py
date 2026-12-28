"""Let the whole field close up behind the safety car, from outside TUM's code (Python 3.8).

TUM puts the safety car on track at the start line at the moment it is called. Cars that have not crossed the line by
then (at Barcelona 2025 everybody more than 44 s behind the leader) queue one safety-car lap later and stay up to a lap
behind for the rest of the race. In reality the safety car picks up the leader and lapped cars may unlap themselves: in 42
safety-car periods of 2022-2026, 0.4 % of the cars were still more than 40 s behind the leader at the end.

SafetyCarQueue wraps Race.vse, which TUM calls once per lap after overtaking and before the lap's race times are final.
From the leader's first safety-car lap it gives late cars the leader's safety-car counters and shortens their lap until
they reach the queue. The order of the cars is not changed. Races without a safety car are untouched.
"""
# Lap time of a car more than 40 s behind the leader under the safety car, relative to a clean lap: lower quartile over
# 708 laps in 2022-2026. The lower quartile, because the median includes laps on which the cars were not yet released.
CATCH_UP = 1.12


class SafetyCarQueue:
    def __init__(self, race, catch_up: float = CATCH_UP):
        if race.vse is None:
            raise ValueError("Enable the VSE before attaching this adapter")
        self.original_vse = race.vse
        self.race = race
        self.catch_up = catch_up

    def __getattr__(self, name):
        return getattr(self.original_vse, name)

    def decide_pitstop(self, **state):
        self.close_up()
        return self.original_vse.decide_pitstop(**state)

    def close_up(self) -> None:
        race, lap, fcy = self.race, self.race.cur_lap, self.race.fcy_handling
        order = [i for i in sorted(range(race.no_drivers), key=lambda i: race.positions[lap, i]) if race.bool_driving[lap, i]]
        leader = order[0]
        phase = fcy["idxs_act_phase"][leader]
        if phase is None or race.fcy_data["phases"][phase][2] != "SC":
            return
        first_lap = fcy["sc_ghost_laps"][leader] == 0
        base = race.track.t_q + race.track.t_gap_racepace
        gap = race.race_pars["min_t_dist_sc"]
        ahead = race.racetimes[lap - 1, leader] + race.laptimes[lap, leader]
        for i in order[1:]:
            before = race.racetimes[lap - 1, i]
            fastest = self.catch_up * base + race.pit_outlap_losses[i]       # an out-lap keeps its pit loss
            if first_lap:                                                    # nobody gains before the queue exists
                fastest = max(fastest, race.laptimes[lap, leader])
            race.laptimes[lap, i] = min(race.laptimes[lap, i], max(ahead + gap - before, fastest))
            ahead = max(ahead + gap, before + race.laptimes[lap, i])
            if fcy["idxs_act_phase"][i] == phase:
                for key in ("sc_ghost_racetimes", "sc_ghost_laps"):
                    fcy[key][i] = fcy[key][leader]
