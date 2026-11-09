"""Replay a clip over the PICO bridge protocol for hardware-free integration checks."""
import argparse
import json
import time

import zmq

from .runtime import configure
configure()
from .motion_utils import MotionPlayer


def serve(motion, base_port=28701, seconds=None, force=False):
    player = MotionPlayer(str(motion), control_dt=0.02)
    context = zmq.Context()
    sockets = []
    try:
        for kind, port in ((zmq.PULL, base_port), (zmq.PUSH, base_port + 1), (zmq.PUSH, base_port + 2)):
            socket = context.socket(kind)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SNDHWM, 10)
            socket.bind(f'tcp://127.0.0.1:{port}')
            sockets.append(socket)
        request, reply, control = sockets
        started = time.monotonic()
        cursor = 0
        while seconds is None or time.monotonic() - started < seconds:
            buttons = {'right_key_one': time.monotonic() - started > 0.25,
                       'right_key_two': force}
            try:
                control.send_json({'controller_buttons': buttons, 'tracking_valid': True}, flags=zmq.NOBLOCK)
            except zmq.Again:
                pass
            if not request.poll(20):
                continue
            message = request.recv_json()
            count = min(128, max(1, int(message.get('need_frames', 5))))
            frames = []
            for _ in range(count):
                state = player.get_state_at_frame(cursor % player.total_frames)
                frames.append({'root_pos': state['body_pos'][0].tolist(),
                               'root_quat': state['body_rot'][0][[3, 0, 1, 2]].tolist(),
                               'dof_pos': state['dof_pos'].tolist()})
                cursor += 1
            try:
                reply.send_json({'frames': frames, 'start': bool(message.get('start'))}, flags=zmq.NOBLOCK)
            except zmq.Again:
                pass
    finally:
        for socket in sockets:
            socket.close(0)
        context.term()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', required=True)
    parser.add_argument('--base-port', type=int, default=28701)
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--force', action='store_true', help='Simulate the B button; use with simulation only.')
    args = parser.parse_args()
    serve(args.motion, args.base_port, args.seconds, args.force)
