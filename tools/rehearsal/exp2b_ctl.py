"""Control of the audit10 machine (track2/exp2b_modal.py) from the VM. Run with the Modal tool's interpreter:

  ~/.local/share/uv/tools/modal/bin/python track2/exp2b_ctl.py run <id> '<shell command>'
  ~/.local/share/uv/tools/modal/bin/python track2/exp2b_ctl.py status [<id>] [-n LINES]
  ~/.local/share/uv/tools/modal/bin/python track2/exp2b_ctl.py wait <id> [seconds]     # exit 0 when done, 3 on time-out
  ~/.local/share/uv/tools/modal/bin/python track2/exp2b_ctl.py kill <id>
  ~/.local/share/uv/tools/modal/bin/python track2/exp2b_ctl.py stop
"""
import sys
import time

import modal

queue = modal.Queue.from_name("pnpl-track2-exp2b-cmd", environment_name="main", create_if_missing=True)
board = modal.Dict.from_name("pnpl-track2-exp2b-status", environment_name="main", create_if_missing=True)


def status():
    try:
        return board["status"], board["alive"]
    except KeyError:
        return {}, None


def show(cid=None, n=25):
    st, alive = status()
    print("machine alive at", alive)
    for c, s in st.items():
        if cid and c != cid:
            continue
        print(f"== {c}: {s.get('state')} rc={s.get('rc')} {s.get('start')} -> {s.get('end')}")
        if cid:
            print("\n".join(s.get("tail", [])[-n:]))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        queue.put({"id": a[1], "sh": a[2]})
        print("queued", a[1])
    elif a[0] == "status":
        n = int(a[a.index("-n") + 1]) if "-n" in a else 25
        show(a[1] if len(a) > 1 and a[1] != "-n" else None, n)
    elif a[0] == "wait":
        t0, lim = time.time(), float(a[2]) if len(a) > 2 else 1500
        while time.time() - t0 < lim:
            s = status()[0].get(a[1], {})
            if s.get("state") == "done":
                show(a[1])
                raise SystemExit(0)
            time.sleep(20)
        show(a[1], 8)
        raise SystemExit(3)
    elif a[0] == "kill":
        queue.put({"id": "__kill__", "sh": a[1]})
    elif a[0] == "stop":
        queue.put({"id": "__stop__", "sh": ""})
