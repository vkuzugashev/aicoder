"""Метрики агента"""
import json
from datetime import datetime
from collections import defaultdict
from pathlib import Path

from ..config import config

class Metrics:
    def __init__(self):
        self.requests = 0
        self.success = 0
        self.failed = 0
        self.interrupted = 0
        self.denied = 0            # отказов песочницы (пути/команды вне рабочей папки)
        self.total_tokens = 0
        self.max_fill = 0
        self.tools_used = defaultdict(int)
        self.start_time = datetime.now()
        self.response_times = []
    
    def record(self, success: bool, tokens: int, time: float, tools: list = None,
               fill: int = 0, interrupted: bool = False):
        self.requests += 1
        if interrupted:
            # Прерванный ход не успех и не провал модели: учитываем отдельно
            self.interrupted += 1
        elif success:
            self.success += 1
        else:
            self.failed += 1
        self.total_tokens += tokens
        self.max_fill = max(self.max_fill, int(fill or 0))
        self.response_times.append(time)
        if tools:
            for t in tools:
                self.tools_used[t] += 1
    
    def stats(self) -> dict:
        avg_time = sum(self.response_times) / len(self.response_times) if self.response_times else 0
        return {
            "requests": self.requests,
            "success_rate": f"{self.success/self.requests*100:.1f}%" if self.requests else "0%",
            "interrupted": self.interrupted,
            "denied": self.denied,
            "total_tokens": f"{self.total_tokens:,}",
            "max_fill": f"{self.max_fill}%",
            "avg_time": f"{avg_time:.2f}s",
            "tools": dict(self.tools_used)
        }
    
    def save(self, path: str = None):
        if path is None:
            path = str(config.LOGS_DIR / f"metrics_{datetime.now():%Y%m%d_%H%M%S}.json")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.stats(), f, indent=2, ensure_ascii=False)

metrics = Metrics()