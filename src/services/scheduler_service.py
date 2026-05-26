from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CronSchedule:
    minute: int = 0
    hour: int = 7
    timezone: str = "America/New_York"

    def expression(self) -> str:
        return f"{self.minute} {self.hour} * * *"


class SchedulerService:
    """Helper for documenting the EC2 cron entrypoint used by BetSki."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[2]

    def cron_command(self, schedule: CronSchedule | None = None) -> str:
        schedule = schedule or CronSchedule()
        script_path = self.project_root / "scripts" / "run_daily_update.sh"
        return f"{schedule.expression()} cd {self.project_root} && {script_path}"
