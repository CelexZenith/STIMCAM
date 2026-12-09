"""Live Blender / FreeCAD viewport streaming server over local TCP JSON-lines."""

import json
import socket
import threading
import numpy as np


class CADBridgeServer:
    """Lightweight local TCP server broadcasting 3D OBBs, room planes, and meshes."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9876) -> None:
        self.host = host
        self.port = int(port)
        self._sock: socket.socket | None = None
        self._clients: list[socket.socket] = []
        self._lock = threading.Lock()
        self._running = False
        self._accept_thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        if self._sock is not None:
            return int(self._sock.getsockname()[1])
        return self.port

    def start(self) -> int:
        """Start listening for Blender/FreeCAD viewport clients; returns bound port."""
        if self._running:
            return self.bound_port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self._running = True
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()
        return self.bound_port

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while self._running:
            try:
                conn, _ = self._sock.accept()
                conn.setblocking(True)
                with self._lock:
                    self._clients.append(conn)
            except socket.timeout:
                continue
            except OSError:
                break

    def broadcast(self, payload: dict) -> int:
        """Send a JSON-line message to all connected Blender/FreeCAD clients."""
        data = (json.dumps(payload) + "\n").encode("utf-8")
        sent = 0
        dead: list[socket.socket] = []
        with self._lock:
            for c in self._clients:
                try:
                    c.sendall(data)
                    sent += 1
                except OSError:
                    dead.append(c)
            for c in dead:
                self._clients.remove(c)
                try:
                    c.close()
                except OSError:
                    pass
        return sent

    def send_scene_update(
        self,
        obbs: list[dict],
        plane_normal: np.ndarray | None = None,
    ) -> int:
        """Broadcast live 3D OBBs and room plane normal."""
        return self.broadcast(
            {
                "type": "scene_update",
                "obbs": obbs,
                "plane_normal": None if plane_normal is None else np.asarray(plane_normal).tolist(),
            }
        )

    def send_mesh(self, name: str, vertices: np.ndarray, faces: np.ndarray) -> int:
        """Broadcast a finalized triangle mesh to connected CAD viewports."""
        return self.broadcast(
            {
                "type": "mesh",
                "name": name,
                "vertices": np.asarray(vertices, dtype=np.float32).tolist(),
                "faces": np.asarray(faces, dtype=np.int32).tolist(),
            }
        )

    def close(self) -> None:
        """Close all client connections and stop the server."""
        self._running = False
        with self._lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients.clear()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
