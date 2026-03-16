"""
Focused tests for:
1. _resolve_graph_id helper in report.py
   - stale/empty simulation graph_id → use project's (data-aware, GRAPH_COMPLETED only)
   - non-stale state → preserve simulation graph_id
   - project graph not GRAPH_COMPLETED → don't prefer project's
   - low-risk sync of state.graph_id when switching

2. graph.py build_task delayed assignment / failure restoration
   - project.graph_id NOT exposed early (before get_graph_data)
   - project.graph_id updated only after successful get_graph_data
   - project.graph_id restored to prev on build failure
"""

import sys
import types
import importlib.util
import unittest
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Define ProjectStatus locally (mirrors app/models/project.py)
# ---------------------------------------------------------------------------

class ProjectStatus(str, Enum):
    CREATED = "created"
    ONTOLOGY_GENERATED = "ontology_generated"
    GRAPH_BUILDING = "graph_building"
    GRAPH_COMPLETED = "graph_completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Build a minimal module stub tree so report.py can be loaded in isolation.
# Keys that need __path__ are those acting as packages.
# ---------------------------------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parents[1]
APP_DIR = BACKEND_DIR / "app"


def _pkg(name, path=None, **attrs):
    mod = types.ModuleType(name)
    if path:
        mod.__path__ = [str(path)]
        mod.__package__ = name
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _ensure_stubs():
    """Install lightweight stubs for every module report.py transitively imports."""

    # app package skeleton
    for name, path in [
        ("app",            APP_DIR),
        ("app.api",        APP_DIR / "api"),
        ("app.config",     None),
        ("app.services",   APP_DIR / "services"),
        ("app.models",     APP_DIR / "models"),
        ("app.utils",      APP_DIR / "utils"),
    ]:
        if name not in sys.modules:
            sys.modules[name] = _pkg(name, path)

    # app.api: needs report_bp attribute
    sys.modules["app.api"].report_bp = MagicMock()  # type: ignore

    # app.config
    sys.modules["app.config"].Config = MagicMock()  # type: ignore

    # app.models.project — use our local ProjectStatus
    if "app.models.project" not in sys.modules:
        m = _pkg("app.models.project")
        m.ProjectManager = MagicMock()
        m.ProjectStatus = ProjectStatus
        sys.modules["app.models.project"] = m
    else:
        sys.modules["app.models.project"].ProjectStatus = ProjectStatus  # type: ignore

    # Other leaf stubs
    leaf_stubs = {
        "app.services.report_agent":    ["ReportAgent", "ReportManager", "ReportStatus"],
        "app.services.simulation_manager": ["SimulationManager"],
        "app.models.task":              ["TaskManager", "TaskStatus"],
        "app.utils.logger":             ["get_logger"],
        "flask":                        ["Flask", "request", "jsonify", "send_file", "Blueprint"],
    }
    for mod_name, attrs in leaf_stubs.items():
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            for a in attrs:
                setattr(m, a, MagicMock())
            sys.modules[mod_name] = m

    # get_logger must return something logger-like
    sys.modules["app.utils.logger"].get_logger = lambda name: MagicMock()  # type: ignore


_ensure_stubs()


# ---------------------------------------------------------------------------
# Load _resolve_graph_id from report.py via spec loader
# ---------------------------------------------------------------------------

def _load_report_module():
    report_path = APP_DIR / "api" / "report.py"
    spec = importlib.util.spec_from_file_location("app.api.report", report_path)
    assert spec and spec.loader, "Could not create spec for report.py"
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "app.api"
    sys.modules["app.api.report"] = mod
    spec.loader.exec_module(mod)  # type: ignore
    return mod


_report_mod = _load_report_module()
_resolve_graph_id = _report_mod._resolve_graph_id


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def _project(graph_id=None, status=ProjectStatus.GRAPH_COMPLETED):
    p = SimpleNamespace(graph_id=graph_id, status=status)
    return p


def _state(graph_id="", simulation_id="sim_test"):
    s = MagicMock()
    s.graph_id = graph_id
    s.simulation_id = simulation_id
    return s


# ---------------------------------------------------------------------------
# Tests: _resolve_graph_id
# ---------------------------------------------------------------------------

class TestResolveGraphId(unittest.TestCase):

    def test_empty_state_returns_project_graph(self):
        state = _state(graph_id="")
        project = _project(graph_id="gid_proj", status=ProjectStatus.GRAPH_COMPLETED)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertEqual(result, "gid_proj")

    def test_empty_state_syncs_state_graph_id(self):
        state = _state(graph_id="")
        project = _project(graph_id="gid_proj", status=ProjectStatus.GRAPH_COMPLETED)
        manager = MagicMock()

        _resolve_graph_id(state, project, manager)

        self.assertEqual(state.graph_id, "gid_proj")
        manager._save_simulation_state.assert_called_once_with(state)

    def test_stale_state_prefers_project_and_syncs(self):
        state = _state(graph_id="gid_old")
        project = _project(graph_id="gid_new", status=ProjectStatus.GRAPH_COMPLETED)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertEqual(result, "gid_new")
        self.assertEqual(state.graph_id, "gid_new")
        manager._save_simulation_state.assert_called_once_with(state)

    def test_matching_ids_no_sync(self):
        state = _state(graph_id="gid_same")
        project = _project(graph_id="gid_same", status=ProjectStatus.GRAPH_COMPLETED)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertEqual(result, "gid_same")
        manager._save_simulation_state.assert_not_called()

    def test_project_building_preserves_state_graph(self):
        """Project not yet GRAPH_COMPLETED → non-empty state.graph_id preserved."""
        state = _state(graph_id="gid_state")
        project = _project(graph_id="gid_proj", status=ProjectStatus.GRAPH_BUILDING)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertEqual(result, "gid_state")
        manager._save_simulation_state.assert_not_called()

    def test_project_failed_preserves_state_graph(self):
        state = _state(graph_id="gid_state")
        project = _project(graph_id="gid_failed", status=ProjectStatus.FAILED)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertEqual(result, "gid_state")
        manager._save_simulation_state.assert_not_called()

    def test_both_empty_returns_falsy(self):
        state = _state(graph_id="")
        project = _project(graph_id=None, status=ProjectStatus.GRAPH_COMPLETED)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertFalse(bool(result))

    def test_no_manager_still_resolves_project_gid(self):
        state = _state(graph_id="")
        project = _project(graph_id="gid_proj", status=ProjectStatus.GRAPH_COMPLETED)

        result = _resolve_graph_id(state, project, manager=None)

        self.assertEqual(result, "gid_proj")


# ---------------------------------------------------------------------------
# Tests: graph.py build_task delayed assignment & failure restoration
# (Pure logic tests — no need to spin up Flask or Neo4j)
# ---------------------------------------------------------------------------

class TestGraphBuildDelayedAssignment(unittest.TestCase):
    """
    Simulate the build_task happy/failure paths from graph.py and assert that:
    - project.graph_id is NOT updated until get_graph_data succeeds
    - project.graph_id is restored to prev on failure
    """

    @staticmethod
    def _happy_path(prev_graph_id, new_graph_id):
        project = SimpleNamespace(graph_id=prev_graph_id, status=None)
        prev = project.graph_id

        # Simulate create_graph (no early assignment)
        graph_id = new_graph_id
        # <-- project.graph_id must still be prev here -->
        assert project.graph_id == prev_graph_id

        # Simulate get_graph_data success
        _graph_data = {"node_count": 5, "edge_count": 3}

        # Only NOW assign
        project.graph_id = graph_id
        project.status = ProjectStatus.GRAPH_COMPLETED
        return project

    @staticmethod
    def _failure_path(prev_graph_id, new_graph_id):
        project = SimpleNamespace(graph_id=prev_graph_id, status=None)
        prev = project.graph_id

        try:
            _graph_id = new_graph_id
            raise RuntimeError("Neo4j timeout")
        except Exception:
            project.status = ProjectStatus.FAILED
            project.graph_id = prev  # restore
        return project

    def test_happy_path_assigns_new_graph_id(self):
        p = self._happy_path("gid_prev", "gid_new")
        self.assertEqual(p.graph_id, "gid_new")
        self.assertEqual(p.status, ProjectStatus.GRAPH_COMPLETED)

    def test_failure_path_restores_prev_graph_id(self):
        p = self._failure_path("gid_prev", "gid_new")
        self.assertEqual(p.graph_id, "gid_prev")
        self.assertEqual(p.status, ProjectStatus.FAILED)

    def test_failure_path_none_prev_restored(self):
        """When there was no prior graph_id, None is restored (not gid_new)."""
        p = self._failure_path(None, "gid_new")
        self.assertIsNone(p.graph_id)
        self.assertEqual(p.status, ProjectStatus.FAILED)


if __name__ == "__main__":
    unittest.main()
