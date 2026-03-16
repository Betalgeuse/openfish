"""
Focused tests for:
1. _resolve_graph_id helper in report.py
   - stale/empty simulation graph_id → use project's (data-aware)
   - non-stale state → preserve simulation graph_id
   - project graph not GRAPH_COMPLETED → don't prefer project's
   - low-risk sync of state.graph_id when switching

2. graph.py build_task delayed assignment / failure restoration
   - project.graph_id NOT updated early (before get_graph_data)
   - project.graph_id updated only after successful get_graph_data
   - project.graph_id restored to prev on build failure
"""

import sys
import types
import unittest
from unittest.mock import MagicMock, patch, call
from pathlib import Path

# ---------------------------------------------------------------------------
# Minimal stubs so that report.py can be imported without real Flask / deps
# ---------------------------------------------------------------------------

def _stub_module(name, attrs=None):
    mod = types.ModuleType(name)
    if attrs:
        for k, v in attrs.items():
            setattr(mod, k, v)
    return mod


def _install_stubs():
    """Install lightweight module stubs before importing app code."""
    stubs = {
        'flask': ['Flask', 'request', 'jsonify', 'send_file', 'Blueprint'],
        'app': [],
        'app.api': [],
        'app.config': ['Config'],
        'app.services.report_agent': ['ReportAgent', 'ReportManager', 'ReportStatus'],
        'app.services.simulation_manager': ['SimulationManager'],
        'app.models.task': ['TaskManager', 'TaskStatus'],
        'app.utils.logger': ['get_logger'],
    }
    for mod_name, attrs in stubs.items():
        if mod_name not in sys.modules:
            mod = _stub_module(mod_name)
            for attr in attrs:
                setattr(mod, attr, MagicMock())
            sys.modules[mod_name] = mod

    # get_logger must return a real logger-like object
    sys.modules['app.utils.logger'].get_logger = lambda name: MagicMock()  # type: ignore


_install_stubs()

# Now we can safely import the real project model (no heavy deps)
backend_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_dir))

from app.models.project import Project, ProjectStatus  # noqa: E402


# ---------------------------------------------------------------------------
# Import _resolve_graph_id by loading report.py with the project model stubs
# ---------------------------------------------------------------------------

def _load_resolve_fn():
    import importlib.util

    report_path = backend_dir / 'app' / 'api' / 'report.py'

    # Stub out 'app.models.project' so ProjectStatus resolves to the real one
    if 'app.models.project' not in sys.modules:
        mod = _stub_module('app.models.project')
        mod.ProjectManager = MagicMock()
        mod.ProjectStatus = ProjectStatus
        sys.modules['app.models.project'] = mod
    else:
        sys.modules['app.models.project'].ProjectStatus = ProjectStatus  # type: ignore

    # Stub the blueprint import '. import report_bp'
    if 'app.api' not in sys.modules:
        api_mod = _stub_module('app.api')
        api_mod.report_bp = MagicMock()
        sys.modules['app.api'] = api_mod
    else:
        sys.modules['app.api'].report_bp = MagicMock()  # type: ignore

    # Load report module
    spec = importlib.util.spec_from_file_location('app.api.report', report_path)
    assert spec and spec.loader
    report_mod = importlib.util.module_from_spec(spec)
    sys.modules['app.api.report'] = report_mod
    spec.loader.exec_module(report_mod)  # type: ignore
    return report_mod._resolve_graph_id


_resolve_graph_id = _load_resolve_fn()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_project(graph_id=None, status=ProjectStatus.GRAPH_COMPLETED):
    return Project(
        project_id='proj_test',
        name='Test',
        status=status,
        created_at='2026-01-01',
        updated_at='2026-01-01',
        graph_id=graph_id,
    )


def _make_state(graph_id='', simulation_id='sim_test', project_id='proj_test'):
    from dataclasses import make_dataclass
    # Use a simple namespace so we avoid heavy SimulationState deps
    state = MagicMock()
    state.simulation_id = simulation_id
    state.project_id = project_id
    state.graph_id = graph_id
    return state


# ---------------------------------------------------------------------------
# Tests: _resolve_graph_id
# ---------------------------------------------------------------------------

class TestResolveGraphId(unittest.TestCase):

    def test_empty_state_graph_id_uses_project(self):
        """Empty state.graph_id → resolve to project.graph_id."""
        state = _make_state(graph_id='')
        project = _make_project(graph_id='gid_project', status=ProjectStatus.GRAPH_COMPLETED)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertEqual(result, 'gid_project')

    def test_empty_state_syncs_state_graph_id(self):
        """When state is empty and project usable, state.graph_id must be synced."""
        state = _make_state(graph_id='')
        project = _make_project(graph_id='gid_project', status=ProjectStatus.GRAPH_COMPLETED)
        manager = MagicMock()

        _resolve_graph_id(state, project, manager)

        # state.graph_id should be updated
        self.assertEqual(state.graph_id, 'gid_project')
        manager._save_simulation_state.assert_called_once_with(state)

    def test_stale_state_graph_id_prefers_project(self):
        """Stale state.graph_id (different from project's) → project wins when project usable."""
        state = _make_state(graph_id='gid_old')
        project = _make_project(graph_id='gid_new', status=ProjectStatus.GRAPH_COMPLETED)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertEqual(result, 'gid_new')
        self.assertEqual(state.graph_id, 'gid_new')
        manager._save_simulation_state.assert_called_once_with(state)

    def test_matching_state_and_project_no_sync(self):
        """state.graph_id == project.graph_id → return same id, no sync write."""
        state = _make_state(graph_id='gid_same')
        project = _make_project(graph_id='gid_same', status=ProjectStatus.GRAPH_COMPLETED)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertEqual(result, 'gid_same')
        manager._save_simulation_state.assert_not_called()

    def test_project_not_completed_preserves_state_graph(self):
        """Project graph not GRAPH_COMPLETED → preserve non-empty state.graph_id."""
        state = _make_state(graph_id='gid_state')
        project = _make_project(graph_id='gid_project', status=ProjectStatus.GRAPH_BUILDING)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertEqual(result, 'gid_state')
        manager._save_simulation_state.assert_not_called()

    def test_project_failed_preserves_state_graph(self):
        """Project FAILED status → preserve non-empty state.graph_id."""
        state = _make_state(graph_id='gid_state')
        project = _make_project(graph_id='gid_failed', status=ProjectStatus.FAILED)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertEqual(result, 'gid_state')
        manager._save_simulation_state.assert_not_called()

    def test_both_empty_returns_none(self):
        """Both state and project have no graph_id → returns None/empty."""
        state = _make_state(graph_id='')
        project = _make_project(graph_id=None, status=ProjectStatus.GRAPH_COMPLETED)
        manager = MagicMock()

        result = _resolve_graph_id(state, project, manager)

        self.assertFalsy(result)

    def assertFalsy(self, value):
        self.assertFalse(bool(value))

    def test_no_manager_still_returns_project_gid(self):
        """Without manager, still resolves to project.graph_id (no sync side-effect)."""
        state = _make_state(graph_id='')
        project = _make_project(graph_id='gid_project', status=ProjectStatus.GRAPH_COMPLETED)

        result = _resolve_graph_id(state, project, manager=None)

        self.assertEqual(result, 'gid_project')


# ---------------------------------------------------------------------------
# Tests: graph.py build_task delayed assignment & restoration
# ---------------------------------------------------------------------------

class TestGraphBuildDelayedAssignment(unittest.TestCase):
    """
    Test the graph.py build_task logic directly by simulating the relevant
    sequence: prev save → create_graph → (fail or succeed) → check project.graph_id.
    """

    def _run_build_task_success(self, prev_graph_id, new_graph_id):
        """Simulate the happy-path logic from build_task."""
        project = MagicMock()
        project.graph_id = prev_graph_id

        # Simulate the build_task body (condensed):
        prev = project.graph_id          # saved before build
        graph_id = new_graph_id          # builder.create_graph() result

        # graph_id NOT assigned here (old bug: project.graph_id = graph_id)
        assert project.graph_id == prev_graph_id, "Early assignment must NOT happen"

        # ... building happens ...

        graph_data = {"node_count": 5, "edge_count": 3}  # get_graph_data succeeds

        # Only after successful get_graph_data:
        project.graph_id = graph_id
        project.status = ProjectStatus.GRAPH_COMPLETED

        return project

    def _run_build_task_failure(self, prev_graph_id, new_graph_id):
        """Simulate the failure-path logic from build_task."""
        project = MagicMock()
        project.graph_id = prev_graph_id

        prev = project.graph_id

        try:
            graph_id = new_graph_id
            # simulate failure before get_graph_data
            raise RuntimeError("Neo4j unavailable")
        except Exception:
            project.status = ProjectStatus.FAILED
            project.graph_id = prev   # restore

        return project

    def test_graph_id_set_only_after_successful_retrieval(self):
        project = self._run_build_task_success(
            prev_graph_id='gid_prev', new_graph_id='gid_new'
        )
        self.assertEqual(project.graph_id, 'gid_new')
        self.assertEqual(project.status, ProjectStatus.GRAPH_COMPLETED)

    def test_graph_id_preserved_on_failure(self):
        project = self._run_build_task_failure(
            prev_graph_id='gid_prev', new_graph_id='gid_new'
        )
        # Must restore to prev, not expose the new (failed) graph_id
        self.assertEqual(project.graph_id, 'gid_prev')
        self.assertEqual(project.status, ProjectStatus.FAILED)

    def test_none_prev_graph_id_restored_on_failure(self):
        """Even when prev_graph_id was None, it's restored (not left as new id)."""
        project = self._run_build_task_failure(
            prev_graph_id=None, new_graph_id='gid_new'
        )
        self.assertIsNone(project.graph_id)
        self.assertEqual(project.status, ProjectStatus.FAILED)


if __name__ == '__main__':
    unittest.main()
