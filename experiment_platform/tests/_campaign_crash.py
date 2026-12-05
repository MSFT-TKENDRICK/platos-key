import json
import sys

from cognitive_core.campaign.service import Campaign


with Campaign.open(sys.argv[1], anchor=sys.argv[2]) as campaign:
    def pause(controller, worker):
        active = controller.state["active"]
        if active["task"] == {"arm": "0", "round": 1, "kind": "propose"} and worker.get("ready_driver"):
            print(json.dumps(active), flush=True)
            sys.stdin.read(1)
    campaign.run(on_spawn=pause)
