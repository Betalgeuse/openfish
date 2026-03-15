from app.utils.zep_paging import (
    Neo4jGraphReader,
    close_graph_reader,
    fetch_all_edges,
    fetch_all_nodes,
    fetch_node_by_uuid,
    fetch_node_edges,
)


class FakeResult:
    def __init__(self, records):
        self._records = records

    def __iter__(self):
        return iter(self._records)

    def single(self):
        return self._records[0] if self._records else None


class FakeSession:
    def __init__(self, scripted_results, calls):
        self._scripted_results = scripted_results
        self._calls = calls

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run(self, query, **params):
        self._calls.append({"query": query, "params": params})
        return FakeResult(self._scripted_results.pop(0))


class FakeDriver:
    def __init__(self, scripted_results):
        self.scripted_results = list(scripted_results)
        self.calls = []
        self.closed = False

    def session(self):
        return FakeSession(self.scripted_results, self.calls)

    def close(self):
        self.closed = True


def test_fetch_all_nodes_with_neo4j_reader_preserves_shape_and_paginates():
    driver = FakeDriver(
        [
            [
                {
                    "uuid": "node-3",
                    "name": "Alice",
                    "labels": ["Entity", "Entity_graph1", "Person"],
                    "attributes": {
                        "uuid": "node-3",
                        "name": "Alice",
                        "group_id": "graph-1",
                        "summary": "summary-a",
                        "created_at": "2026-01-01T00:00:00Z",
                        "role": "teacher",
                    },
                    "summary": "summary-a",
                    "created_at": "2026-01-01T00:00:00Z",
                    "group_id": "graph-1",
                },
                {
                    "uuid": "node-2",
                    "name": "Bob",
                    "labels": ["Entity", "Entity_graph1", "Student"],
                    "attributes": {
                        "uuid": "node-2",
                        "name": "Bob",
                        "group_id": "graph-1",
                        "summary": "summary-b",
                        "created_at": "2026-01-01T00:00:00Z",
                        "grade": 4,
                    },
                    "summary": "summary-b",
                    "created_at": "2026-01-01T00:00:00Z",
                    "group_id": "graph-1",
                },
            ],
            [
                {
                    "uuid": "node-1",
                    "name": "Carol",
                    "labels": ["Entity", "Entity_graph1", "Parent"],
                    "attributes": {
                        "uuid": "node-1",
                        "name": "Carol",
                        "group_id": "graph-1",
                        "summary": "summary-c",
                        "created_at": "2026-01-01T00:00:00Z",
                        "city": "Seoul",
                    },
                    "summary": "summary-c",
                    "created_at": "2026-01-01T00:00:00Z",
                    "group_id": "graph-1",
                }
            ],
        ]
    )

    reader = Neo4jGraphReader(driver=driver)
    nodes = fetch_all_nodes(reader, "graph-1", page_size=2, max_items=3)

    assert [node.uuid_ for node in nodes] == ["node-3", "node-2", "node-1"]
    assert nodes[0].uuid == "node-3"
    assert nodes[0].labels == ["Person"]
    assert nodes[0].attributes == {"role": "teacher"}
    assert nodes[2].attributes == {"city": "Seoul"}
    assert driver.calls[0]["params"]["uuid_cursor"] is None
    assert driver.calls[1]["params"]["uuid_cursor"] == "node-2"


def test_fetch_all_edges_with_neo4j_reader_preserves_shape_and_extra_fields():
    driver = FakeDriver(
        [
            [
                {
                    "uuid": "edge-2",
                    "name": "knows",
                    "fact": "Alice knows Bob",
                    "source_node_uuid": "node-3",
                    "target_node_uuid": "node-2",
                    "attributes": {
                        "uuid": "edge-2",
                        "name": "knows",
                        "group_id": "graph-1",
                        "fact": "Alice knows Bob",
                        "created_at": "2026-01-01T00:00:00Z",
                        "episodes": ["ep-1"],
                        "confidence": 0.9,
                    },
                    "created_at": "2026-01-01T00:00:00Z",
                    "valid_at": "2026-01-01T00:00:00Z",
                    "invalid_at": None,
                    "expired_at": None,
                    "episodes": ["ep-1"],
                    "group_id": "graph-1",
                },
                {
                    "uuid": "edge-1",
                    "name": "supports",
                    "fact": "Carol supports Alice",
                    "source_node_uuid": "node-1",
                    "target_node_uuid": "node-3",
                    "attributes": {
                        "uuid": "edge-1",
                        "name": "supports",
                        "group_id": "graph-1",
                        "fact": "Carol supports Alice",
                        "created_at": "2026-01-01T00:00:00Z",
                        "episodes": ["ep-2"],
                        "confidence": 0.7,
                    },
                    "created_at": "2026-01-01T00:00:00Z",
                    "valid_at": None,
                    "invalid_at": None,
                    "expired_at": None,
                    "episodes": ["ep-2"],
                    "group_id": "graph-1",
                },
            ],
            [],
        ]
    )

    reader = Neo4jGraphReader(driver=driver)
    edges = fetch_all_edges(reader, "graph-1", page_size=2)

    assert [edge.uuid_ for edge in edges] == ["edge-2", "edge-1"]
    assert edges[0].uuid == "edge-2"
    assert edges[0].attributes == {"confidence": 0.9}
    assert edges[0].episode_ids == ["ep-1"]
    assert driver.calls[1]["params"]["uuid_cursor"] == "edge-1"


def test_fetch_node_by_uuid_and_fetch_node_edges_support_graph_reader_cleanup():
    driver = FakeDriver(
        [
            [
                {
                    "uuid": "node-3",
                    "name": "Alice",
                    "labels": ["Entity", "Entity_graph1", "Person"],
                    "attributes": {
                        "uuid": "node-3",
                        "name": "Alice",
                        "group_id": "graph-1",
                        "summary": "summary-a",
                        "created_at": "2026-01-01T00:00:00Z",
                        "role": "teacher",
                    },
                    "summary": "summary-a",
                    "created_at": "2026-01-01T00:00:00Z",
                    "group_id": "graph-1",
                }
            ],
            [
                {
                    "uuid": "edge-9",
                    "name": "knows",
                    "fact": "Alice knows Bob",
                    "source_node_uuid": "node-3",
                    "target_node_uuid": "node-2",
                    "attributes": {
                        "uuid": "edge-9",
                        "name": "knows",
                        "group_id": "graph-1",
                        "fact": "Alice knows Bob",
                        "created_at": "2026-01-01T00:00:00Z",
                        "episodes": ["ep-3"],
                        "strength": 5,
                    },
                    "created_at": "2026-01-01T00:00:00Z",
                    "valid_at": None,
                    "invalid_at": None,
                    "expired_at": None,
                    "episodes": ["ep-3"],
                    "group_id": "graph-1",
                }
            ],
        ]
    )

    reader = Neo4jGraphReader(driver=driver, owns_driver=True)
    node = fetch_node_by_uuid(reader, "graph-1", "node-3")
    edges = fetch_node_edges(reader, None, "node-3")

    assert node is not None
    assert node.uuid == "node-3"
    assert node.attributes == {"role": "teacher"}
    assert edges[0].source_node_uuid == "node-3"
    assert driver.calls[1]["params"]["graph_id"] is None

    close_graph_reader(reader)
    assert driver.closed is True
