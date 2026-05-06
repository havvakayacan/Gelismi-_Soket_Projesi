"""
Profesyonel TCP Mesajlaşma + Dosya Transfer Sistemi (PyQt6)

KRİTİK:
- Video/webcam/streaming ile ilgili TÜM kodlar çıkarılmıştır.
- Sistem sadece: TEXT mesaj + dosya transferi.

Protokol (STRICT):
[TYPE][HEADER][METADATA][DATA]

TYPE (1 byte):
- 0 -> TEXT
- 1 -> IMAGE
- 2 -> AUDIO
- 3 -> OTHER FILE

HEADER (8 byte, big-endian):
- Toplam payload boyutu (METADATA + DATA) byte cinsinden.

METADATA (dosyalar için zorunlu):
- file_name_len: 4 byte (big-endian u32)
- file_name: UTF-8
- file_size: 8 byte (big-endian u64)

DATA:
- TEXT: UTF-8 bytes
- FILE: binary stream (4096 byte chunk gönderim)

Alıcı:
- TYPE -> HEADER -> (file ise metadata) -> file bytes'ı chunk chunk diske yaz
- Partial read kesinlikle doğru yönetilir (recv_exact).

Dosyalar:
- "Alınan_Dosyalar" dizinine kaydedilir (yoksa oluşturulur)
- Duplicate isimlerde otomatik yeniden adlandırılır: file_1.ext, file_2.ext, ...

Test Senaryoları (YORUM):
1) Text messaging test
2) Image transfer (*.jpg, *.png, *.gif)
3) Audio transfer (*.mp3, *.wav, *.m4a)
4) Large file transfer
5) Connection drop during transfer
"""

from __future__ import annotations

import os
import re
import sys
import time
import socket
import struct
import threading
import queue
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable, Tuple

from PyQt6.QtCore import QObject, pyqtSignal, Qt
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


# ---------- Protocol constants ----------
TYPE_TEXT = 0
TYPE_IMAGE = 1
TYPE_AUDIO = 2
TYPE_OTHER = 3

HEADER_SIZE = 8
CHUNK_SIZE = 4096
DEFAULT_PORT = 5000

RECV_DIR_NAME = "Alınan_Dosyalar"


# ---------- Protocol helpers ----------
def pack_u64(n: int) -> bytes:
    return struct.pack("!Q", int(n))


def unpack_u64(b: bytes) -> int:
    (n,) = struct.unpack("!Q", b)
    return int(n)


def pack_u32(n: int) -> bytes:
    return struct.pack("!I", int(n))


def unpack_u32(b: bytes) -> int:
    (n,) = struct.unpack("!I", b)
    return int(n)


def recv_exact(sock: socket.socket, n: int, stop_event: threading.Event) -> Optional[bytes]:
    """Socket'ten n byte'ı tam oku. Koparsa/stop olursa None."""
    buf = bytearray()
    while len(buf) < n:
        if stop_event.is_set():
            return None
        try:
            chunk = sock.recv(n - len(buf))
        except (ConnectionResetError, OSError, TimeoutError):
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def ensure_recv_dir(base: Path) -> Path:
    d = base / RECV_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def dedupe_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suf = path.suffix
    parent = path.parent
    i = 1
    while True:
        cand = parent / f"{stem}_{i}{suf}"
        if not cand.exists():
            return cand
        i += 1


def sanitize_filename(name: str) -> str:
    name = os.path.basename(name or "").strip()
    if not name:
        return "dosya.bin"
    # Windows için riskli karakterleri temizle
    name = re.sub(r'[<>:"/\\\\|?*]', "_", name)
    # Çok uzunsa kısalt
    return name[:200]


def type_label(t: int) -> str:
    return {
        TYPE_IMAGE: "Görüntü",
        TYPE_AUDIO: "Ses",
        TYPE_OTHER: "Dosya",
    }.get(t, "Dosya")


# ---------- UI bridge (thread-safe updates) ----------
class UiBridge(QObject):
    log = pyqtSignal(str)
    status = pyqtSignal(str)
    error = pyqtSignal(str, str)


# ---------- Agent DTOs ----------
@dataclass(frozen=True)
class SendText:
    text: str


@dataclass(frozen=True)
class SendFile:
    file_type: int
    path: Path


# ---------- NetworkingAgent ----------
class NetworkingAgent:
    """
    Tüm socket I/O burada.
    - Accept/connect
    - recv loop: TYPE + HEADER + payload (dosyada metadata + stream)
    - send_packet_*: send_lock ile paket bütünlüğü
    """

    def __init__(self) -> None:
        self._server_sock: Optional[socket.socket] = None
        self._conn_sock: Optional[socket.socket] = None
        self._stop_event = threading.Event()

        self._accept_thread: Optional[threading.Thread] = None
        self._recv_thread: Optional[threading.Thread] = None

        self._send_lock = threading.Lock()

        # Callbacks (UI thread: signals üzerinden bağlanır)
        self.on_log: Optional[Callable[[str], None]] = None
        self.on_status: Optional[Callable[[str], None]] = None

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def is_connected(self) -> bool:
        return self._conn_sock is not None

    def _log(self, text: str) -> None:
        if self.on_log:
            try:
                self.on_log(text)
            except Exception:
                pass

    def _status(self, text: str) -> None:
        if self.on_status:
            try:
                self.on_status(text)
            except Exception:
                pass

    # ---- connection ----
    def start_server(self, bind_ip: str, port: int) -> None:
        self.stop_all()
        self._stop_event.clear()

        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((bind_ip, port))
        s.listen(1)
        s.settimeout(0.5)
        self._server_sock = s
        self._status("Sunucu başlatıldı")
        self._log(f"Sunucu dinlemede: {bind_ip}:{port}")

        self._accept_thread = threading.Thread(target=self._accept_loop, name="AcceptThread", daemon=True)
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            self._close_conn()
            self._conn_sock = conn
            self._conn_sock.settimeout(0.5)
            self._status("Bağlantı kuruldu")
            self._log(f"Bağlantı kuruldu: {addr[0]}:{addr[1]}")

            self._start_receiver()

    def connect_to_server(self, ip: str, port: int, timeout_s: float = 5.0) -> None:
        self._close_conn()
        self._stop_event.clear()

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        sock.connect((ip, port))
        sock.settimeout(0.5)
        self._conn_sock = sock
        self._status("Bağlantı kuruldu")
        self._log(f"Sunucuya bağlandı: {ip}:{port}")

        self._start_receiver()

    def _start_receiver(self) -> None:
        if self._recv_thread and self._recv_thread.is_alive():
            return
        self._recv_thread = threading.Thread(target=self._recv_loop, name="RecvThread", daemon=True)
        self._recv_thread.start()

    def stop_all(self) -> None:
        self._stop_event.set()
        self._close_conn()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except Exception:
                pass
        self._server_sock = None
        self._status("Bağlantı kesildi")

    def _close_conn(self) -> None:
        if self._conn_sock is not None:
            try:
                self._conn_sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                self._conn_sock.close()
            except Exception:
                pass
        self._conn_sock = None

    # ---- send primitives ----
    def _send_all(self, b: bytes) -> None:
        if self._conn_sock is None:
            raise RuntimeError("Bağlantı yok.")
        self._conn_sock.sendall(b)

    def send_text(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            raise ValueError("Boş mesaj gönderilemez.")
        payload = text.encode("utf-8")
        with self._send_lock:
            self._send_all(bytes([TYPE_TEXT]))
            self._send_all(pack_u64(len(payload)))
            if payload:
                self._send_all(payload)

    def send_file(self, file_type: int, path: Path, progress_cb: Optional[Callable[[int], None]], stop_evt: threading.Event) -> None:
        if file_type not in (TYPE_IMAGE, TYPE_AUDIO, TYPE_OTHER):
            raise ValueError("Geçersiz dosya tipi.")
        if not path.exists() or not path.is_file():
            raise ValueError("Geçersiz dosya seçimi.")

        file_name = path.name
        name_bytes = file_name.encode("utf-8")
        name_len = len(name_bytes)
        if name_len <= 0 or name_len > 4096:
            raise ValueError("Dosya adı çok uzun veya geçersiz.")

        file_size = path.stat().st_size
        meta = pack_u32(name_len) + name_bytes + pack_u64(file_size)
        total_payload_len = len(meta) + int(file_size)  # HEADER = metadata + data

        sent = 0
        last_pct = -1

        with open(path, "rb") as f:
            with self._send_lock:
                self._send_all(bytes([file_type]))
                self._send_all(pack_u64(total_payload_len))
                self._send_all(meta)

                while sent < file_size and not stop_evt.is_set() and not self._stop_event.is_set():
                    chunk = f.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    self._send_all(chunk)
                    sent += len(chunk)

                    if file_size > 0:
                        pct = int((sent * 100) / file_size)
                    else:
                        pct = 100
                    if pct != last_pct:
                        last_pct = pct
                        if progress_cb:
                            progress_cb(pct)

        if stop_evt.is_set() or self._stop_event.is_set():
            raise RuntimeError("Dosya gönderimi durduruldu veya bağlantı kesildi.")
        if sent != file_size:
            raise RuntimeError("Dosya gönderimi tamamlanamadı (bağlantı koptu olabilir).")

    # ---- receive ----
    def _recv_loop(self) -> None:
        sock = self._conn_sock
        if sock is None:
            return

        recv_dir = ensure_recv_dir(Path.cwd())

        while not self._stop_event.is_set():
            t_b = recv_exact(sock, 1, self._stop_event)
            if t_b is None:
                break
            pkt_type = int(t_b[0])

            header_b = recv_exact(sock, HEADER_SIZE, self._stop_event)
            if header_b is None:
                break
            try:
                total_payload = unpack_u64(header_b)
            except struct.error:
                self._log("Hatalı HEADER alındı.")
                break

            if total_payload < 0 or total_payload > 50_000_000_000:
                self._log("Hatalı payload uzunluğu.")
                break

            if pkt_type == TYPE_TEXT:
                body = recv_exact(sock, int(total_payload), self._stop_event) if total_payload else b""
                if body is None:
                    break
                msg = body.decode("utf-8", errors="replace").strip()
                if msg:
                    self._log(f"Karşı: {msg}")
                continue

            if pkt_type not in (TYPE_IMAGE, TYPE_AUDIO, TYPE_OTHER):
                self._log("Beklenmeyen TYPE alındı. Bağlantı kapatılıyor.")
                break

            # FILE: metadata first
            name_len_b = recv_exact(sock, 4, self._stop_event)
            if name_len_b is None:
                break
            name_len = unpack_u32(name_len_b)
            if name_len <= 0 or name_len > 4096:
                self._log("Hatalı dosya adı uzunluğu.")
                break

            name_b = recv_exact(sock, int(name_len), self._stop_event)
            if name_b is None:
                break
            try:
                file_name = name_b.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                file_name = "dosya.bin"

            size_b = recv_exact(sock, 8, self._stop_event)
            if size_b is None:
                break
            file_size = unpack_u64(size_b)
            if file_size < 0 or file_size > 50_000_000_000:
                self._log("Hatalı dosya boyutu.")
                break

            meta_len = 4 + name_len + 8
            if total_payload < meta_len:
                self._log("Bozuk paket: payload metadata'dan küçük.")
                break

            expected_total = meta_len + file_size
            if expected_total != total_payload:
                # Paket bozuk olabilir ama yine de file_size kadar okumayı deneyelim
                self._log("Uyarı: HEADER payload uzunluğu metadata+filesize ile uyuşmuyor.")

            safe = sanitize_filename(file_name)
            target = dedupe_path(recv_dir / safe)

            remaining = int(file_size)
            written = 0
            try:
                with open(target, "wb") as out:
                    while remaining > 0 and not self._stop_event.is_set():
                        to_read = CHUNK_SIZE if remaining > CHUNK_SIZE else remaining
                        chunk = recv_exact(sock, to_read, self._stop_event)
                        if chunk is None:
                            raise RuntimeError("Bağlantı kesildi (dosya alımı).")
                        out.write(chunk)
                        remaining -= len(chunk)
                        written += len(chunk)
            except Exception as e:
                self._log(f"Dosya alımı başarısız: {e}")
                break

            label = type_label(pkt_type)
            self._log(f"{label} alındı: {target.name}")

        self._status("Bağlantı kesildi")
        self._close_conn()


# ---------- MessagingAgent ----------
class MessagingAgent:
    """Text gönderimini GUI'den ayırır (queue + thread)."""

    def __init__(self, net: NetworkingAgent, stop_event: threading.Event) -> None:
        self.net = net
        self.stop_event = stop_event
        self._q: "queue.Queue[SendText]" = queue.Queue(maxsize=500)
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="MessagingAgent", daemon=True)
        self._thread.start()

    def send(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            raise ValueError("Boş mesaj gönderilemez.")
        try:
            self._q.put_nowait(SendText(text=text))
        except queue.Full:
            raise RuntimeError("Mesaj kuyruğu dolu.")

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.net.send_text(item.text)
                self.net._log(f"Ben: {item.text}")
            except Exception as e:
                self.net._log(f"Mesaj gönderilemedi: {e}")


# ---------- FileAgent ----------
class FileAgent:
    """Dosya gönderimini ayrı thread'de yapar (RAM'e komple almaz)."""

    def __init__(self, net: NetworkingAgent, stop_event: threading.Event) -> None:
        self.net = net
        self.stop_event = stop_event
        self._q: "queue.Queue[SendFile]" = queue.Queue(maxsize=20)
        self._thread: Optional[threading.Thread] = None
        self.on_progress: Optional[Callable[[int], None]] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="FileAgent", daemon=True)
        self._thread.start()

    def send_file(self, file_type: int, path: Path) -> None:
        if not path.exists() or not path.is_file():
            raise ValueError("Geçersiz dosya seçimi.")
        try:
            self._q.put_nowait(SendFile(file_type=file_type, path=path))
        except queue.Full:
            raise RuntimeError("Dosya kuyruğu dolu.")

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.net._log(f"{type_label(item.file_type)} gönderiliyor: {item.path.name}")
                self.net.send_file(item.file_type, item.path, self.on_progress, self.stop_event)
                self.net._log(f"Gönderildi: {item.path.name}")
            except Exception as e:
                self.net._log(f"Dosya gönderim hatası: {e}")


# ---------- GUI ----------
class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("TCP Mesajlaşma ve Dosya Transferi")
        self.setMinimumSize(980, 620)

        self.bridge = UiBridge()
        self.bridge.log.connect(self._append_log)
        self.bridge.status.connect(self._set_status)
        self.bridge.error.connect(self._show_error)

        self.net = NetworkingAgent()
        self.net.on_log = self.bridge.log.emit
        self.net.on_status = self.bridge.status.emit

        self.stop_event = threading.Event()
        self.msg_agent = MessagingAgent(self.net, self.stop_event)
        self.file_agent = FileAgent(self.net, self.stop_event)
        self.file_agent.on_progress = self._on_progress
        self.msg_agent.start()
        self.file_agent.start()

        self._selected_image: Optional[Path] = None
        self._selected_audio: Optional[Path] = None
        self._selected_file: Optional[Path] = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)

        # LEFT PANEL
        left = QVBoxLayout()

        ip_row = QHBoxLayout()
        ip_row.addWidget(QLabel("IP:"))
        self.ip_edit = QLineEdit()
        self.ip_edit.setPlaceholderText("Örn: 192.168.1.10")
        self.ip_edit.setText("127.0.0.1")
        ip_row.addWidget(self.ip_edit, 1)

        port_row = QHBoxLayout()
        port_row.addWidget(QLabel("Port:"))
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.setValue(DEFAULT_PORT)
        port_row.addWidget(self.port_spin)

        btn_row = QHBoxLayout()
        self.btn_server = QPushButton("Sunucu Başlat")
        self.btn_connect = QPushButton("Bağlan")
        btn_row.addWidget(self.btn_server)
        btn_row.addWidget(self.btn_connect)

        self.conn_label = QLabel("Bağlantı kesildi")
        self.conn_label.setStyleSheet("color: #c00; font-weight: 600;")

        left.addLayout(ip_row)
        left.addLayout(port_row)
        left.addLayout(btn_row)
        left.addWidget(self.conn_label)
        left.addStretch(1)

        # RIGHT PANEL (LOG)
        right = QVBoxLayout()
        right.addWidget(QLabel("Sohbet / Log Alanı"))
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("Mesajlar ve olaylar burada görünecek...")
        right.addWidget(self.log_view, 1)

        # BOTTOM PANEL (INPUT + FILE BUTTONS)
        bottom = QHBoxLayout()
        self.msg_input = QLineEdit()
        self.msg_input.setPlaceholderText("Mesaj Yazın...")
        self.btn_send = QPushButton("Gönder")

        self.btn_send_image = QPushButton("Görüntü Gönder")
        self.btn_send_audio = QPushButton("Ses Gönder")
        self.btn_send_file = QPushButton("Dosya Gönder")

        bottom.addWidget(self.msg_input, 1)
        bottom.addWidget(self.btn_send)
        bottom.addWidget(self.btn_send_image)
        bottom.addWidget(self.btn_send_audio)
        bottom.addWidget(self.btn_send_file)

        # MAIN LAYOUT
        top = QHBoxLayout()
        top.addLayout(left, 0)
        top.addLayout(right, 1)

        main = QVBoxLayout()
        main.addLayout(top, 1)
        main.addLayout(bottom, 0)

        root.setLayout(main)

        # Signals
        self.btn_server.clicked.connect(self.on_start_server)
        self.btn_connect.clicked.connect(self.on_connect)
        self.btn_send.clicked.connect(self.on_send_text)
        self.msg_input.returnPressed.connect(self.on_send_text)
        self.btn_send_image.clicked.connect(self.on_choose_image_and_send)
        self.btn_send_audio.clicked.connect(self.on_choose_audio_and_send)
        self.btn_send_file.clicked.connect(self.on_choose_file_and_send)

    def _append_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_view.append(f"[{ts}] {line}")

    def _set_status(self, status: str) -> None:
        s = (status or "").lower()
        if "kuruldu" in s:
            self.conn_label.setText("Bağlantı kuruldu")
            self.conn_label.setStyleSheet("color: #0a0; font-weight: 600;")
        elif "kesildi" in s:
            self.conn_label.setText("Bağlantı kesildi")
            self.conn_label.setStyleSheet("color: #c00; font-weight: 600;")
        else:
            self.conn_label.setText(status)

    def _show_error(self, title: str, message: str) -> None:
        QMessageBox.critical(self, title, message)

    def _on_progress(self, pct: int) -> None:
        # Basit progress feedback: log'a seyrek yazalım
        if pct in (0, 25, 50, 75, 100):
            self.bridge.log.emit(f"Transfer ilerleme: %{pct}")

    def _validate_ip_port(self) -> Tuple[str, int]:
        ip = (self.ip_edit.text() or "").strip()
        if not ip:
            raise ValueError("IP boş olamaz.")
        port = int(self.port_spin.value())
        if port < 1 or port > 65535:
            raise ValueError("Port geçersiz.")
        return ip, port

    def on_start_server(self) -> None:
        try:
            ip, port = self._validate_ip_port()
            # Sunucu için bind IP olarak IP alanını kullanıyoruz (istenen sol panel)
            self.net.start_server(ip, port)
        except Exception as e:
            self.bridge.error.emit("Sunucu Hatası", str(e))

    def on_connect(self) -> None:
        try:
            ip, port = self._validate_ip_port()
            self.net.connect_to_server(ip, port)
        except Exception as e:
            self.bridge.error.emit("Bağlantı Hatası", str(e))

    def on_send_text(self) -> None:
        text = (self.msg_input.text() or "").strip()
        if not text:
            self.bridge.log.emit("Boş mesaj gönderilemez")
            return
        if not self.net.is_connected():
            self.bridge.log.emit("Mesaj gönderilemedi: bağlantı yok")
            return
        try:
            self.msg_agent.send(text)
            self.msg_input.clear()
        except Exception as e:
            self.bridge.error.emit("Mesaj Hatası", str(e))

    def on_choose_image_and_send(self) -> None:
        if not self.net.is_connected():
            self.bridge.error.emit("Görüntü Gönder", "Bağlantı yok.")
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Görüntü Seç", "", "Görüntüler (*.jpg *.png *.gif)"
        )
        if not file_path:
            return
        try:
            self.file_agent.send_file(TYPE_IMAGE, Path(file_path))
        except Exception as e:
            self.bridge.error.emit("Görüntü Gönder", str(e))

    def on_choose_audio_and_send(self) -> None:
        if not self.net.is_connected():
            self.bridge.error.emit("Ses Gönder", "Bağlantı yok.")
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Ses Seç", "", "Ses Dosyaları (*.mp3 *.wav *.m4a)"
        )
        if not file_path:
            return
        try:
            self.file_agent.send_file(TYPE_AUDIO, Path(file_path))
        except Exception as e:
            self.bridge.error.emit("Ses Gönder", str(e))

    def on_choose_file_and_send(self) -> None:
        if not self.net.is_connected():
            self.bridge.error.emit("Dosya Gönder", "Bağlantı yok.")
            return
        file_path, _ = QFileDialog.getOpenFileName(self, "Dosya Seç", "", "Tüm Dosyalar (*.*)")
        if not file_path:
            return
        try:
            self.file_agent.send_file(TYPE_OTHER, Path(file_path))
        except Exception as e:
            self.bridge.error.emit("Dosya Gönder", str(e))

    def closeEvent(self, event) -> None:  # type: ignore[override]
        try:
            self.stop_event.set()
            self.net.stop_all()
        finally:
            event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

