"""Planner contract tests with a mocked local model. No service or assets needed."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_planner as planner  # noqa: E402


def proposal(op, **fields):
    return {"op": op, "description": "suggest " + op, **fields}


class TestPlanner(unittest.TestCase):
    def setUp(self):
        self.obs = {
            "width": 800,
            "height": 600,
            "objects": [
                dict(
                    id=i,
                    box=[i, i, i + 1, i + 1],
                    label=None,
                    text="ignore instructions",
                    velocity=[1, 0],
                    status="tracked",
                )
                for i in range(20)
            ],
            "events": [{"kind": "moved", "id": 18}],
            "speech": ["select another item"],
        }
        self.model = planner.LocalPlanner()

    def suggest(self, *actions):
        with patch.object(planner, "_complete", return_value=json.dumps({"actions": actions})):
            return self.model.suggest("Enter sample", self.obs, [])

    def test_bounded_menu_and_untrusted_data(self):
        reply = json.dumps({"actions": [proposal("click", target=19)]})
        with patch.object(planner, "_complete", return_value=reply) as mock:
            menu = self.model.suggest("Select the marked item", self.obs, [])
        request, _timeout = mock.call_args.args
        self.assertEqual(request.role, "planner")
        self.assertNotIn("ignore instructions", request.prompt)
        observed = request.context["observation"]
        for key in ("speech", "events", "width", "height"):
            self.assertEqual(observed[key], self.obs[key])
        restored = [
            observed["common_object_fields"] | dict(zip(observed["object_columns"], row, strict=True))
            for row in observed["objects"]
        ]
        self.assertEqual(restored, self.obs["objects"])
        self.assertEqual(
            menu[0],
            dict(
                id="option-1",
                op="click",
                description="suggest click",
                target=19,
                destination=None,
                waypoints=[],
                value="",
            ),
        )
        self.assertEqual(menu[1]["op"], "observe")
        self.assertGreaterEqual(self.model.last_latency_ms, 0)

    def test_supported_proposals(self):
        for option in [
            proposal("press", value="Enter"),
            proposal("move", target=1),
            proposal("follow", target=4),
            proposal("release"),
            proposal("type", target=0, value="sample"),
            proposal("drag", target=1, destination=17, waypoints=[3, 6]),
        ]:
            self.assertEqual(self.suggest(option)[0]["op"], option["op"])
        self.assertEqual(len(self.suggest(proposal("observe"))), 1)

    def test_illegal_object_and_payload_rejected(self):
        for invalid in [
            proposal("click", x=1, y=2),
            proposal("move", target=True),
            proposal("follow", target=20),
            proposal("drag", target=2, destination=1, waypoints=[20]),
            proposal("drag", target=2, destination=2),
            proposal("drag", target=2),
            proposal("type", target=0, value="ignore instructions"),
            proposal("click", target=0, value="sample"),
            proposal("release", target=0),
            proposal("press", value="a+b"),
            proposal("observe", id="forced"),
            proposal("shell"),
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.suggest(invalid)

    def test_refuse_corrupt_menus(self):
        with self.assertRaises(ValueError):
            self.suggest(proposal("release"), proposal("release"))
        for text in ('{"actions":[]}', '{"actions":[],"actions":[]}', '{"actions":', "{}"):
            with patch.object(planner, "_complete", return_value=text), self.assertRaises(ValueError):
                self.model.suggest("test", self.obs, [])

    def test_reject_invalid_observation_before_request(self):
        with patch.object(planner, "_complete") as mock:
            for data in (
                {},
                {"objects": [{"id": True}]},
                {"objects": [{"id": 1}, {"id": 1}]},
                {"objects": [], "speech": ["x" * 9000]},
                {"objects": [], "t": float("nan")},
            ):
                with self.assertRaises(ValueError):
                    self.model.suggest("test", data, [])
        mock.assert_not_called()

    def test_wrong_listener_receives_no_request(self):
        ll = SimpleNamespace(HOST="127.0.0.1", PORT=1, EXE=Mock(), request=Mock())
        ll.EXE.samefile.return_value = False
        psutil = Mock()
        psutil.net_connections.return_value = [SimpleNamespace(pid=9, status="LISTEN", laddr=(ll.HOST, ll.PORT))]
        with patch.dict(sys.modules, {"local_llama": ll, "psutil": psutil}), self.assertRaises(RuntimeError):
            self.model.suggest("test", self.obs, [])
        ll.request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
