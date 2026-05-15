"""
Workforce Modelling Tool - State Government Education Department
================================================================
Models workforce scenarios including attrition, recruitment, retirement,
promotion pathways, skill gaps, and budget projections.
"""

import random
import math
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


# ─────────────────────────────────────────────
# ENUMERATIONS & CONSTANTS
# ─────────────────────────────────────────────

class Role(Enum):
    TEACHER           = "Teacher"
    SENIOR_TEACHER    = "Senior Teacher"
    HEAD_OF_DEPT      = "Head of Department"
    DEPUTY_PRINCIPAL  = "Deputy Principal"
    PRINCIPAL         = "Principal"
    SUPPORT_STAFF     = "Support Staff"
    ADMIN             = "Administration"
    COUNSELLOR        = "Counsellor"
    PSYCHOLOGIST      = "Psychologist"


class Region(Enum):
    METROPOLITAN = "Metropolitan"
    REGIONAL     = "Regional"
    RURAL        = "Rural"
    REMOTE       = "Remote"


class EmploymentType(Enum):
    PERMANENT    = "Permanent"
    TEMPORARY    = "Temporary"
    CASUAL       = "Casual"
    CONTRACT     = "Contract"


# Average annual salary (AUD) by role
SALARY_BANDS: dict[Role, float] = {
    Role.TEACHER:           85_000,
    Role.SENIOR_TEACHER:   100_000,
    Role.HEAD_OF_DEPT:     115_000,
    Role.DEPUTY_PRINCIPAL: 130_000,
    Role.PRINCIPAL:        155_000,
    Role.SUPPORT_STAFF:     65_000,
    Role.ADMIN:             72_000,
    Role.COUNSELLOR:        92_000,
    Role.PSYCHOLOGIST:     105_000,
}

# Annual attrition rate by region (higher in remote areas)
REGIONAL_ATTRITION: dict[Region, float] = {
    Region.METROPOLITAN: 0.07,
    Region.REGIONAL:     0.10,
    Region.RURAL:        0.13,
    Region.REMOTE:       0.18,
}

# Promotion probability (per annum) by role → next role
PROMOTION_PATHS: dict[Role, tuple[Role, float]] = {
    Role.TEACHER:           (Role.SENIOR_TEACHER,    0.08),
    Role.SENIOR_TEACHER:    (Role.HEAD_OF_DEPT,      0.05),
    Role.HEAD_OF_DEPT:      (Role.DEPUTY_PRINCIPAL,  0.04),
    Role.DEPUTY_PRINCIPAL:  (Role.PRINCIPAL,         0.06),
}

RETIREMENT_AGE = 63          # average retirement age
RECRUITMENT_LAG_YEARS = 0.5  # average months to fill a vacancy (as fraction of year)
SALARY_ESCALATION = 0.03     # 3 % annual salary growth (enterprise agreement)
ONCOST_RATE = 0.25           # superannuation + leave loading + on-costs


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────

@dataclass
class Employee:
    emp_id:          int
    name:            str
    role:            Role
    region:          Region
    employment_type: EmploymentType
    age:             int
    years_in_role:   int
    fte:             float = 1.0   # full-time equivalent (0.5 = part-time)

    @property
    def salary(self) -> float:
        base = SALARY_BANDS[self.role]
        # increment of 2 % per year of service, capped at 20 %
        increment = min(self.years_in_role * 0.02, 0.20)
        return round(base * (1 + increment) * self.fte, 2)

    @property
    def total_cost(self) -> float:
        return round(self.salary * (1 + ONCOST_RATE), 2)


@dataclass
class WorkforceSnapshot:
    year: int
    employees:          list[Employee] = field(default_factory=list)
    new_hires:          int = 0
    separations:        int = 0
    retirements:        int = 0
    promotions:         int = 0
    vacancies:          int = 0

    @property
    def headcount(self) -> int:
        return len(self.employees)

    @property
    def fte_total(self) -> float:
        return round(sum(e.fte for e in self.employees), 2)

    @property
    def total_salary_cost(self) -> float:
        return round(sum(e.total_cost for e in self.employees), 2)

    @property
    def by_role(self) -> dict[Role, int]:
        counts: dict[Role, int] = {r: 0 for r in Role}
        for e in self.employees:
            counts[e.role] += 1
        return counts

    @property
    def by_region(self) -> dict[Region, int]:
        counts: dict[Region, int] = {r: 0 for r in Region}
        for e in self.employees:
            counts[e.region] += 1
        return counts

    @property
    def teacher_ratio(self) -> float:
        """Proportion of workforce in classroom-facing roles."""
        classroom = sum(
            1 for e in self.employees
            if e.role in (Role.TEACHER, Role.SENIOR_TEACHER, Role.HEAD_OF_DEPT)
        )
        return round(classroom / self.headcount, 3) if self.headcount else 0.0


# ─────────────────────────────────────────────
# SCENARIO CONFIGURATION
# ─────────────────────────────────────────────

@dataclass
class ScenarioConfig:
    name:                  str
    projection_years:      int   = 5
    enrolment_growth_rate: float = 0.02   # annual student enrolment growth
    extra_attrition_rate:  float = 0.00   # additional attrition on top of baseline
    recruitment_boost:     int   = 0      # extra hires per year
    graduate_intake:       int   = 20     # new graduate teachers per year
    remote_incentive:      bool  = False  # remote incentive payment (+15 % salary)
    early_retirement_age:  int   = 63     # age at which retirement is modelled
    budget_cap_million:    Optional[float] = None   # annual wage-bill ceiling (AUD M)
    random_seed:           int   = 42


# ─────────────────────────────────────────────
# WORKFORCE MODEL
# ─────────────────────────────────────────────

class WorkforceModel:
    """
    Simulates workforce evolution for a state-government education department
    over a multi-year projection horizon.
    """

    def __init__(self, initial_workforce: list[Employee], config: ScenarioConfig):
        self.config   = config
        self.history:  list[WorkforceSnapshot] = []
        random.seed(config.random_seed)

        # Deep-copy initial workforce into year-0 snapshot
        snap0 = WorkforceSnapshot(year=0, employees=list(initial_workforce))
        self.history.append(snap0)

    # ── helpers ────────────────────────────────

    @staticmethod
    def _make_hire(emp_id: int, role: Role, region: Region,
                   employment_type: EmploymentType = EmploymentType.PERMANENT) -> Employee:
        """Generate a new-hire employee with realistic age distribution."""
        age_map = {
            Role.TEACHER:           (23, 30),
            Role.SENIOR_TEACHER:    (30, 42),
            Role.HEAD_OF_DEPT:      (35, 48),
            Role.DEPUTY_PRINCIPAL:  (40, 52),
            Role.PRINCIPAL:         (45, 58),
            Role.SUPPORT_STAFF:     (22, 55),
            Role.ADMIN:             (22, 50),
            Role.COUNSELLOR:        (25, 45),
            Role.PSYCHOLOGIST:      (26, 46),
        }
        lo, hi = age_map.get(role, (25, 50))
        return Employee(
            emp_id          = emp_id,
            name            = f"EMP-{emp_id:05d}",
            role            = role,
            region          = region,
            employment_type = employment_type,
            age             = random.randint(lo, hi),
            years_in_role   = 0,
            fte             = random.choice([1.0, 1.0, 1.0, 0.8, 0.6]),
        )

    def _attrition_probability(self, emp: Employee) -> float:
        base = REGIONAL_ATTRITION[emp.region]
        # Temporary staff leave at higher rates
        if emp.employment_type == EmploymentType.TEMPORARY:
            base += 0.05
        if emp.employment_type == EmploymentType.CASUAL:
            base += 0.10
        return min(base + self.config.extra_attrition_rate, 0.50)

    # ── main simulation loop ────────────────────

    def run(self) -> list[WorkforceSnapshot]:
        _id_counter = max(e.emp_id for e in self.history[0].employees) + 1

        for yr in range(1, self.config.projection_years + 1):
            prev_employees = [e for e in self.history[-1].employees]
            next_employees: list[Employee] = []
            new_hires = 0
            separations = 0
            retirements = 0
            promotions = 0

            # ── age / progress existing staff ──
            for emp in prev_employees:
                emp.age           += 1
                emp.years_in_role += 1

            # ── retirement ──
            retiring = [e for e in prev_employees if e.age >= self.config.early_retirement_age]
            retirements = len(retiring)
            prev_employees = [e for e in prev_employees if e not in retiring]

            # ── voluntary attrition ──
            leaving = [
                e for e in prev_employees
                if random.random() < self._attrition_probability(e)
            ]
            separations = len(leaving)
            prev_employees = [e for e in prev_employees if e not in leaving]

            # ── promotions ──
            for emp in prev_employees:
                if emp.role in PROMOTION_PATHS:
                    next_role, prob = PROMOTION_PATHS[emp.role]
                    if random.random() < prob:
                        emp.role         = next_role
                        emp.years_in_role = 0
                        promotions += 1

            # ── enrolment-driven demand for teachers ──
            enrolment_multiplier = (1 + self.config.enrolment_growth_rate) ** yr
            target_teachers = int(
                sum(1 for e in self.history[0].employees
                    if e.role in (Role.TEACHER, Role.SENIOR_TEACHER))
                * enrolment_multiplier
            )
            current_teachers = sum(
                1 for e in prev_employees
                if e.role in (Role.TEACHER, Role.SENIOR_TEACHER)
            )
            teacher_gap = max(target_teachers - current_teachers, 0)

            # ── replacement hires (backfill attrition + retirements) ──
            vacancies_to_fill = separations + retirements + teacher_gap
            hires_this_year   = vacancies_to_fill + self.config.recruitment_boost

            # Graduate intake (fixed pipeline)
            for _ in range(self.config.graduate_intake):
                region = random.choices(
                    list(Region),
                    weights=[0.50, 0.25, 0.15, 0.10]
                )[0]
                hire = self._make_hire(_id_counter, Role.TEACHER, region)
                hire.age = random.randint(22, 27)
                next_employees.append(hire)
                _id_counter += 1
                new_hires += 1

            # Experienced hires to fill remaining vacancies
            experience_hires = max(hires_this_year - self.config.graduate_intake, 0)
            for _ in range(experience_hires):
                role   = random.choices(
                    [Role.TEACHER, Role.SENIOR_TEACHER, Role.SUPPORT_STAFF,
                     Role.ADMIN, Role.COUNSELLOR],
                    weights=[0.55, 0.15, 0.15, 0.10, 0.05]
                )[0]
                region = random.choices(
                    list(Region),
                    weights=[0.50, 0.25, 0.15, 0.10]
                )[0]
                next_employees.append(self._make_hire(_id_counter, role, region))
                _id_counter += 1
                new_hires += 1

            # Remote incentive: boost remote hires
            if self.config.remote_incentive:
                for _ in range(5):
                    hire = self._make_hire(_id_counter, Role.TEACHER, Region.REMOTE)
                    next_employees.append(hire)
                    _id_counter += 1
                    new_hires += 1

            all_employees = prev_employees + next_employees

            # ── apply salary escalation ──
            # (salary property is computed, so we track it via years; escalation is structural)
            # Adjust salary bands globally each year
            for role in SALARY_BANDS:
                SALARY_BANDS[role] = round(SALARY_BANDS[role] * (1 + SALARY_ESCALATION), 2)

            # ── budget cap: shed temporary/casual staff if over cap ──
            snap = WorkforceSnapshot(
                year        = yr,
                employees   = all_employees,
                new_hires   = new_hires,
                separations = separations,
                retirements = retirements,
                promotions  = promotions,
                vacancies   = vacancies_to_fill,
            )

            if self.config.budget_cap_million:
                cap = self.config.budget_cap_million * 1_000_000
                while snap.total_salary_cost > cap:
                    # Remove casual staff first, then temporary
                    removable = [
                        e for e in snap.employees
                        if e.employment_type in (EmploymentType.CASUAL,
                                                 EmploymentType.TEMPORARY)
                    ]
                    if not removable:
                        break
                    snap.employees.remove(removable[0])

            self.history.append(snap)

        return self.history

    # ── reporting ────────────────────────────────

    def print_summary(self) -> None:
        cfg = self.config
        width = 72
        print("=" * width)
        print(f"  WORKFORCE MODELLING — EDUCATION DEPARTMENT")
        print(f"  Scenario: {cfg.name}")
        print("=" * width)

        headers = (
            f"{'Year':>4}  {'HC':>6}  {'FTE':>7}  "
            f"{'Hires':>6}  {'Sep':>5}  {'Ret':>5}  {'Promo':>6}  "
            f"{'Wage Bill $M':>13}  {'Tchr%':>6}"
        )
        print(headers)
        print("-" * width)

        for snap in self.history:
            print(
                f"{snap.year:>4}  "
                f"{snap.headcount:>6}  "
                f"{snap.fte_total:>7.1f}  "
                f"{snap.new_hires:>6}  "
                f"{snap.separations:>5}  "
                f"{snap.retirements:>5}  "
                f"{snap.promotions:>6}  "
                f"{snap.total_salary_cost/1_000_000:>13.2f}  "
                f"{snap.teacher_ratio:>6.1%}"
            )

        print("=" * width)

        # Role distribution at final year
        final = self.history[-1]
        print(f"\nROLE DISTRIBUTION — Year {final.year}")
        print("-" * 40)
        for role, count in sorted(final.by_role.items(), key=lambda x: -x[1]):
            if count:
                print(f"  {role.value:<22} {count:>5}")

        print(f"\nREGION DISTRIBUTION — Year {final.year}")
        print("-" * 40)
        for region, count in final.by_region.items():
            print(f"  {region.value:<22} {count:>5}")

        print(f"\nAGE PROFILE — Year {final.year}")
        print("-" * 40)
        ages = [e.age for e in final.employees]
        buckets = [(20, 30), (30, 40), (40, 50), (50, 60), (60, 75)]
        for lo, hi in buckets:
            n = sum(1 for a in ages if lo <= a < hi)
            bar = "█" * (n // 5)
            print(f"  {lo}-{hi:<4}  {n:>5}  {bar}")

        print(f"\nSKILL GAP ALERT — Year {final.year}")
        print("-" * 40)
        near_retirement = sum(
            1 for e in final.employees
            if e.age >= (cfg.early_retirement_age - 5)
        )
        print(f"  Staff within 5 yrs of retirement : {near_retirement}")
        counsellors = final.by_role.get(Role.COUNSELLOR, 0)
        psychologists = final.by_role.get(Role.PSYCHOLOGIST, 0)
        print(f"  Counsellors                      : {counsellors}")
        print(f"  Psychologists                    : {psychologists}")
        support = final.by_role.get(Role.SUPPORT_STAFF, 0)
        print(f"  Learning Support Staff           : {support}")
        print("=" * width)


# ─────────────────────────────────────────────
# INITIAL WORKFORCE FACTORY
# ─────────────────────────────────────────────

def build_initial_workforce(seed: int = 42) -> list[Employee]:
    """
    Constructs a realistic starting workforce of ~1,200 staff
    across all roles and regions.
    """
    random.seed(seed)
    employees: list[Employee] = []
    emp_id = 1

    composition = [
        # (Role,                        count, age_lo, age_hi, region_weights)
        (Role.TEACHER,           650, 24, 58, [0.50, 0.25, 0.15, 0.10]),
        (Role.SENIOR_TEACHER,    180, 32, 58, [0.50, 0.25, 0.15, 0.10]),
        (Role.HEAD_OF_DEPT,       80, 35, 60, [0.55, 0.22, 0.14, 0.09]),
        (Role.DEPUTY_PRINCIPAL,   50, 40, 62, [0.60, 0.22, 0.12, 0.06]),
        (Role.PRINCIPAL,          40, 45, 63, [0.60, 0.22, 0.12, 0.06]),
        (Role.SUPPORT_STAFF,      80, 22, 60, [0.48, 0.26, 0.16, 0.10]),
        (Role.ADMIN,              60, 22, 58, [0.60, 0.22, 0.12, 0.06]),
        (Role.COUNSELLOR,         35, 26, 55, [0.55, 0.23, 0.14, 0.08]),
        (Role.PSYCHOLOGIST,       25, 28, 55, [0.62, 0.20, 0.12, 0.06]),
    ]

    emp_types = [
        EmploymentType.PERMANENT,
        EmploymentType.PERMANENT,
        EmploymentType.PERMANENT,
        EmploymentType.TEMPORARY,
        EmploymentType.CASUAL,
    ]

    for role, count, age_lo, age_hi, rw in composition:
        for _ in range(count):
            region = random.choices(list(Region), weights=rw)[0]
            age = random.randint(age_lo, age_hi)
            yir = random.randint(0, min(age - age_lo + 1, 15))
            etype = random.choice(emp_types)
            employees.append(Employee(
                emp_id          = emp_id,
                name            = f"EMP-{emp_id:05d}",
                role            = role,
                region          = region,
                employment_type = etype,
                age             = age,
                years_in_role   = yir,
                fte             = random.choice([1.0, 1.0, 1.0, 0.8, 0.6]),
            ))
            emp_id += 1

    return employees


# ─────────────────────────────────────────────
# SCENARIO DEFINITIONS
# ─────────────────────────────────────────────

SCENARIOS: list[ScenarioConfig] = [
    ScenarioConfig(
        name                  = "Baseline (Status Quo)",
        projection_years      = 5,
        enrolment_growth_rate = 0.02,
        extra_attrition_rate  = 0.00,
        recruitment_boost     = 0,
        graduate_intake       = 20,
        remote_incentive      = False,
        early_retirement_age  = RETIREMENT_AGE,
        budget_cap_million    = None,
        random_seed           = 42,
    ),
    ScenarioConfig(
        name                  = "High Growth (3 % enrolment + recruitment boost)",
        projection_years      = 5,
        enrolment_growth_rate = 0.03,
        extra_attrition_rate  = 0.00,
        recruitment_boost     = 30,
        graduate_intake       = 40,
        remote_incentive      = False,
        early_retirement_age  = RETIREMENT_AGE,
        budget_cap_million    = None,
        random_seed           = 42,
    ),
    ScenarioConfig(
        name                  = "Attrition Crisis (high turnover + budget cap)",
        projection_years      = 5,
        enrolment_growth_rate = 0.02,
        extra_attrition_rate  = 0.05,   # extra 5 % on top of regional baseline
        recruitment_boost     = 0,
        graduate_intake       = 20,
        remote_incentive      = False,
        early_retirement_age  = RETIREMENT_AGE,
        budget_cap_million    = 125.0,  # hard wage-bill ceiling
        random_seed           = 42,
    ),
    ScenarioConfig(
        name                  = "Remote Incentive Strategy",
        projection_years      = 5,
        enrolment_growth_rate = 0.02,
        extra_attrition_rate  = 0.00,
        recruitment_boost     = 10,
        graduate_intake       = 25,
        remote_incentive      = True,
        early_retirement_age  = RETIREMENT_AGE,
        budget_cap_million    = None,
        random_seed           = 42,
    ),
    ScenarioConfig(
        name                  = "Early Retirement Incentive (age 60)",
        projection_years      = 5,
        enrolment_growth_rate = 0.02,
        extra_attrition_rate  = 0.00,
        recruitment_boost     = 15,
        graduate_intake       = 35,
        remote_incentive      = False,
        early_retirement_age  = 60,     # earlier retirement trigger
        budget_cap_million    = None,
        random_seed           = 42,
    ),
]


# ─────────────────────────────────────────────
# COMPARISON REPORT
# ─────────────────────────────────────────────

def compare_scenarios(results: dict[str, list[WorkforceSnapshot]]) -> None:
    print("\n")
    print("=" * 80)
    print("  SCENARIO COMPARISON — FINAL YEAR OUTCOMES")
    print("=" * 80)
    hdr = (
        f"  {'Scenario':<42} {'HC':>6}  {'FTE':>7}  "
        f"{'Wage $M':>8}  {'Tchr%':>6}"
    )
    print(hdr)
    print("-" * 80)
    for name, history in results.items():
        final = history[-1]
        print(
            f"  {name:<42} "
            f"{final.headcount:>6}  "
            f"{final.fte_total:>7.1f}  "
            f"{final.total_salary_cost/1_000_000:>8.2f}  "
            f"{final.teacher_ratio:>6.1%}"
        )
    print("=" * 80)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

def main() -> None:
    print("\n╔══════════════════════════════════════════════════════════════════════╗")
    print("║    STATE GOVERNMENT — EDUCATION DEPARTMENT WORKFORCE MODELLING       ║")
    print("╚══════════════════════════════════════════════════════════════════════╝\n")

    initial_workforce = build_initial_workforce(seed=42)
    print(f"Initial workforce loaded: {len(initial_workforce)} staff\n")

    all_results: dict[str, list[WorkforceSnapshot]] = {}

    for scenario in SCENARIOS:
        print(f"\n{'─' * 72}")
        print(f"  Running: {scenario.name}")
        print(f"{'─' * 72}")

        # Reset salary bands for each scenario (they get mutated during simulation)
        global SALARY_BANDS
        SALARY_BANDS = {
            Role.TEACHER:           85_000,
            Role.SENIOR_TEACHER:   100_000,
            Role.HEAD_OF_DEPT:     115_000,
            Role.DEPUTY_PRINCIPAL: 130_000,
            Role.PRINCIPAL:        155_000,
            Role.SUPPORT_STAFF:     65_000,
            Role.ADMIN:             72_000,
            Role.COUNSELLOR:        92_000,
            Role.PSYCHOLOGIST:     105_000,
        }

        model = WorkforceModel(
            initial_workforce=[
                Employee(
                    emp_id          = e.emp_id,
                    name            = e.name,
                    role            = e.role,
                    region          = e.region,
                    employment_type = e.employment_type,
                    age             = e.age,
                    years_in_role   = e.years_in_role,
                    fte             = e.fte,
                )
                for e in initial_workforce
            ],
            config=scenario,
        )

        history = model.run()
        model.print_summary()
        all_results[scenario.name] = history

    compare_scenarios(all_results)
    print("\nModelling complete.\n")


if __name__ == "__main__":
    main()
