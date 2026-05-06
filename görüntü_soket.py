"""
Gerçek zamanlı webcam yayın projesi (TCP Socket + OpenCV + PyQt6)

Mimari (ZORUNLU):
- CaptureAgent: Kameradan frame alır, FPS kontrol eder, queue'ya yazar (doluysa düşürür)
- ProcessingAgent: Frame'i JPEG'e çevirir (kalite ayarlı), bytes üretir
- NetworkingAgent:
  - Protokol: [TYPE(1 byte)][8 byte HEADER][DATA]
    - TYPE: 'V' = Video (JPEG), 'T' = Text (UTF-8)
    - HEADER: big-endian uzunluk (DATA byte sayısı)
  - Alıcı: TYPE + HEADER'ı eksiksiz okur, tam body uzunluğunu loop ile çeker, tipe göre route eder
- MessagingAgent:
  - Metin mesajlarını asenkron gönderir (ayrı thread + queue)
  - Gelen metin mesajları GUI'ye thread-safe iletilir (Qt signal)

Test Senaryoları (YORUM):
1) Başarılı bağlantı ve yayın:
   - PC1: "Sunucu Başlat" (port 5000)
   - PC2: IP'ye PC1 IP yaz -> "İstemci Bağlan" -> "Yayın Başlat"
2) Yayın sırasında istemci kopması:
   - PC2 yayın yaparken uygulamayı kapat / Wi-Fi kapat; PC1 arayüzde bağlantı kesildi mesajı
3) Geçersiz IP testi:
   - IP alanına "999.1.1.1" veya "abc" yaz -> "İstemci Bağlan" hata mesajı

Chat Test Senaryoları (YORUM):
1) Yayın akarken mesaj gönder:
   - PC2 yayın yaparken "Mesaj Yazın..." alanına yaz -> "Gönder"
2) Frame alırken mesaj al:
   - PC1 görüntü izlerken PC2'den mesaj yolla; sohbet geçmişine düşmeli
3) Hızlı mesaj gönderimi:
   - Art arda 20 mesaj gönder; UI donmamalı, video akışı devam etmeli
4) Chat sırasında bağlantı kopması:
   - Chatleşirken istemciyi kapat; "Bağlantı kesildi" durumu ve mesaj gönderememe hatası
"""

from __future__ import annotations

import sys
import time
import socket
import struct
import threading
import queue
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from PyQt6.QtCore import Qt, QTimer, QObject, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QGridLayout,
    QGroupBox,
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


HEADER_SIZE = 8  # 8 byte big-endian frame length
DEFAULT_PORT = 5000
DEFAULT_FPS = 20
DEFAULT_JPEG_QUALITY = 75
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480

TYPE_VIDEO = b"V"
TYPE_TEXT = b"T"


def _now_ms() -> int:
    return int(time.time() * 1000)


def pack_header(frame_len: int) -> bytes:
    if frame_len < 0:
        raise ValueError("frame_len negatif olamaz")
    return struct.pack("!Q", frame_len)  # unsigned long long, big-endian


def unpack_header(header: bytes) -> int:
    (n,) = struct.unpack("!Q", header)
    return int(n)


def recv_exact(sock: socket.socket, n: int, stop_event: threading.Event) -> Optional[bytes]:
    """Socket'ten n byte'ı eksiksiz oku. Stop istenirse None döndür."""
    buf = bytearray()
    while len(buf) < n:
        if stop_event.is_set():
            return None
        try:
            chunk = sock.recv(n - len(buf))
        except (ConnectionResetError, OSError):
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    return QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()


@dataclass
class FramePacket:
    jpeg_bytes: bytes
    created_ms: int


class MessagingAgent:
    """Metin mesajlarını video akışından bağımsız olarak gönderir."""

    def __init__(
        self,
        net: "NetworkingAgent",
        stop_event: threading.Event,
        max_queue: int = 50,
    ) -> None:
        self.net = net
        self.stop_event = stop_event
        self._q: "queue.Queue[str]" = queue.Queue(maxsize=max_queue)
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="MessagingAgent", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def send_text(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            raise ValueError("Boş mesaj gönderilemez.")
        try:
            self._q.put_nowait(text)
        except queue.Full:
            # Gerçek zaman önceliği: kuyruk doluysa en yeni mesajı düşür
            raise RuntimeError("Mesaj kuyruğu dolu. Lütfen tekrar deneyin.")

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                msg = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.net.send_packet(TYPE_TEXT, msg.encode("utf-8"))
            except Exception:
                # Bağlantı yoksa / koptuysa status üzerinden bildir
                self.net._status("Mesaj gönderilemedi: bağlantı yok veya kesildi.")


class CaptureAgent:
    def __init__(
        self,
        out_queue: "queue.Queue[np.ndarray]",
        stop_event: threading.Event,
        fps: int = DEFAULT_FPS,
        size: Tuple[int, int] = (DEFAULT_WIDTH, DEFAULT_HEIGHT),
        camera_index: int = 0,
    ) -> None:
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.fps = max(1, int(fps))
        self.size = size
        self.camera_index = camera_index
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="CaptureAgent", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass

    def _run(self) -> None:
        self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            # Kamera bulunamadı: queue'ya None göndermek yerine sadece dur
            self.stop_event.set()
            return

        target_dt = 1.0 / float(self.fps)
        last_t = time.perf_counter()
        while not self.stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            if self.size:
                frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)

            # Gerçek zaman önceliği: kuyruk doluysa frame düşür
            try:
                self.out_queue.put_nowait(frame)
            except queue.Full:
                pass

            # FPS limit
            now = time.perf_counter()
            elapsed = now - last_t
            sleep_for = target_dt - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)
            last_t = time.perf_counter()


class ProcessingAgent:
    def __init__(
        self,
        in_queue: "queue.Queue[np.ndarray]",
        out_queue: "queue.Queue[FramePacket]",
        stop_event: threading.Event,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ) -> None:
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.jpeg_quality = int(np.clip(jpeg_quality, 10, 95))
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="ProcessingAgent", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        while not self.stop_event.is_set():
            try:
                frame = self.in_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            ok, buf = cv2.imencode(".jpg", frame, encode_params)
            if not ok:
                continue
            pkt = FramePacket(jpeg_bytes=buf.tobytes(), created_ms=_now_ms())
            try:
                self.out_queue.put_nowait(pkt)
            except queue.Full:
                # En yeni frame'ler daha değerli: doluysa düşür
                pass


class NetworkingAgent:
    def __init__(self) -> None:
        self._server_sock: Optional[socket.socket] = None
        self._conn_sock: Optional[socket.socket] = None

        self._accept_thread: Optional[threading.Thread] = None
        self._recv_thread: Optional[threading.Thread] = None
        self._send_thread: Optional[threading.Thread] = None

        self._stop_event = threading.Event()
        self._send_lock = threading.Lock()

        # Alıcıdan çıkan son frame (thread-safe)
        self._latest_frame_lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None

        # Status callback'leri (GUI'ye yazmak için)
        self.on_status: Optional[callable] = None
        self.on_text: Optional[callable] = None

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def latest_frame(self) -> Optional[np.ndarray]:
        with self._latest_frame_lock:
            if self._latest_bgr is None:
                return None
            return self._latest_bgr.copy()

    def _set_latest_frame(self, frame: np.ndarray) -> None:
        with self._latest_frame_lock:
            self._latest_bgr = frame

    def _status(self, text: str) -> None:
        if self.on_status:
            try:
                self.on_status(text)
            except Exception:
                pass

    def _text(self, text: str) -> None:
        if self.on_text:
            try:
                self.on_text(text)
            except Exception:
                pass

    def is_connected(self) -> bool:
        return self._conn_sock is not None

    def send_packet(self, pkt_type: bytes, payload: bytes) -> None:
        """TYPE + HEADER + PAYLOAD atomik gönderim (send_lock ile)."""
        if self._conn_sock is None:
            raise RuntimeError("Bağlantı yok.")
        if not isinstance(pkt_type, (bytes, bytearray)) or len(pkt_type) != 1:
            raise ValueError("pkt_type 1 byte olmalı.")
        if payload is None:
            payload = b""
        header = pack_header(len(payload))
        with self._send_lock:
            # tek paket atomik şekilde ardışık yazılsın
            self._conn_sock.sendall(pkt_type)
            self._conn_sock.sendall(header)
            if payload:
                self._conn_sock.sendall(payload)

    # ---------- Server (Receiver) ----------
    def start_server(self, bind_ip: str, port: int) -> None:
        self.stop_all()
        self._stop_event.clear()

        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((bind_ip, port))
        self._server_sock.listen(1)
        self._server_sock.settimeout(0.5)
        self._status(f"Sunucu başlatıldı. Dinleniyor: {bind_ip}:{port}")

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

            # Var olan bağlantı varsa kapat
            self._close_conn()
            self._conn_sock = conn
            self._conn_sock.settimeout(0.5)
            self._status(f"İstemci bağlandı: {addr[0]}:{addr[1]}")

            self._recv_thread = threading.Thread(target=self._recv_loop, name="RecvThread", daemon=True)
            self._recv_thread.start()

    def _recv_loop(self) -> None:
        sock = self._conn_sock
        if sock is None:
            return
        while not self._stop_event.is_set():
            pkt_type = recv_exact(sock, 1, self._stop_event)
            if pkt_type is None:
                break

            header = recv_exact(sock, HEADER_SIZE, self._stop_event)
            if header is None:
                break

            try:
                data_len = unpack_header(header)
            except struct.error:
                break

            if data_len < 0 or data_len > 50_000_000:  # basit güvenlik limiti
                self._status("Hatalı paket uzunluğu alındı.")
                break

            body = recv_exact(sock, int(data_len), self._stop_event) if data_len else b""
            if body is None:
                break

            if pkt_type == TYPE_VIDEO:
                if not body:
                    continue
                arr = np.frombuffer(body, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                self._set_latest_frame(frame)
            elif pkt_type == TYPE_TEXT:
                try:
                    msg = body.decode("utf-8", errors="replace")
                except Exception:
                    msg = "<çözülemeyen mesaj>"
                msg = msg.strip()
                if msg:
                    self._text(msg)
            else:
                self._status("Bilinmeyen paket tipi alındı. Bağlantı kapatılıyor.")
                break

        self._status("Bağlantı kesildi (alıcı).")
        self._close_conn()

    # ---------- Client (Sender) ----------
    def connect_to_server(self, server_ip: str, port: int, timeout_s: float = 5.0) -> None:
        self._close_conn()
        self._stop_event.clear()

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        sock.connect((server_ip, port))
        sock.settimeout(0.5)
        self._conn_sock = sock
        self._status(f"Sunucuya bağlandı: {server_ip}:{port}")

        # İstemci tarafında da alıcı thread'i başlat (çift yönlü chat/video için)
        self._recv_thread = threading.Thread(target=self._recv_loop, name="RecvThread", daemon=True)
        self._recv_thread.start()

    def start_sending(self, in_queue: "queue.Queue[FramePacket]") -> None:
        if self._send_thread and self._send_thread.is_alive():
            return
        if self._conn_sock is None:
            raise RuntimeError("Önce sunucuya bağlanmalısınız.")
        self._send_thread = threading.Thread(
            target=self._send_loop, args=(in_queue,), name="SendThread", daemon=True
        )
        self._send_thread.start()

    def _send_loop(self, in_queue: "queue.Queue[FramePacket]") -> None:
        while not self._stop_event.is_set():
            try:
                pkt = in_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            payload = pkt.jpeg_bytes
            try:
                self.send_packet(TYPE_VIDEO, payload)
            except (BrokenPipeError, ConnectionResetError, OSError):
                break
        self._status("Bağlantı kesildi (gönderici).")
        self._close_conn()

    # ---------- Common cleanup ----------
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

    def stop_all(self) -> None:
        self._stop_event.set()
        self._close_conn()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except Exception:
                pass
        self._server_sock = None
        self._status("Durdu.")


class UiBridge(QObject):
    status = pyqtSignal(str)
    incoming_text = pyqtSignal(str)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Gerçek Zamanlı Webcam Yayını (TCP)")
        self.setMinimumSize(920, 620)

        self.net = NetworkingAgent()

        # Thread-safe GUI köprüsü (Qt signals)
        self.bridge = UiBridge()
        self.bridge.status.connect(self._set_status)
        self.bridge.incoming_text.connect(self._on_incoming_text)
        self.net.on_status = self.bridge.status.emit
        self.net.on_text = self.bridge.incoming_text.emit

        # Gönderici pipeline
        self.capture_stop = threading.Event()
        self.proc_stop = threading.Event()
        self.capture_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=2)
        self.send_q: "queue.Queue[FramePacket]" = queue.Queue(maxsize=3)
        self.capture_agent: Optional[CaptureAgent] = None
        self.proc_agent: Optional[ProcessingAgent] = None

        # Chat (MessagingAgent)
        self.msg_stop = threading.Event()
        self.msg_agent = MessagingAgent(self.net, self.msg_stop)
        self.msg_agent.start()

        self._last_fps_ts = time.perf_counter()
        self._frame_counter = 0
        self._rx_fps = 0.0

        self._build_ui()

        self.timer = QTimer(self)
        self.timer.setInterval(30)  # ~33 fps gui refresh max
        self.timer.timeout.connect(self._refresh_view)
        self.timer.start()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)

        self.video_label = QLabel("Görüntü yok")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: #111; color: #ddd; border: 1px solid #333;")
        self.video_label.setMinimumSize(640, 480)

        # Bağlantı kutusu
        conn_box = QGroupBox("Bağlantı Ayarları")
        conn_layout = QGridLayout()
        conn_box.setLayout(conn_layout)

        self.ip_edit = QLineEdit()
        self.ip_edit.setPlaceholderText("Sunucu IP (ör. 192.168.1.10)")
        self.ip_edit.setText("127.0.0.1")

        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.setValue(DEFAULT_PORT)

        self.bind_ip_edit = QLineEdit()
        self.bind_ip_edit.setPlaceholderText("Sunucu Bind IP (0.0.0.0 önerilir)")
        self.bind_ip_edit.setText("0.0.0.0")

        self.btn_server = QPushButton("Sunucu Başlat")
        self.btn_client = QPushButton("İstemci Bağlan")

        conn_layout.addWidget(QLabel("Sunucu IP:"), 0, 0)
        conn_layout.addWidget(self.ip_edit, 0, 1)
        conn_layout.addWidget(QLabel("Port:"), 0, 2)
        conn_layout.addWidget(self.port_spin, 0, 3)

        conn_layout.addWidget(QLabel("Sunucu Bind IP:"), 1, 0)
        conn_layout.addWidget(self.bind_ip_edit, 1, 1)
        conn_layout.addWidget(self.btn_server, 1, 2)
        conn_layout.addWidget(self.btn_client, 1, 3)

        # Yayın kutusu
        stream_box = QGroupBox("Yayın Kontrolü (İstemci)")
        stream_layout = QGridLayout()
        stream_box.setLayout(stream_layout)

        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(DEFAULT_FPS)

        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(10, 95)
        self.quality_spin.setValue(DEFAULT_JPEG_QUALITY)

        self.btn_start_stream = QPushButton("Yayın Başlat")
        self.btn_stop_stream = QPushButton("Yayın Durdur")
        self.btn_stop_stream.setEnabled(True)

        stream_layout.addWidget(QLabel("FPS:"), 0, 0)
        stream_layout.addWidget(self.fps_spin, 0, 1)
        stream_layout.addWidget(QLabel("JPEG Kalitesi:"), 0, 2)
        stream_layout.addWidget(self.quality_spin, 0, 3)
        stream_layout.addWidget(self.btn_start_stream, 1, 2)
        stream_layout.addWidget(self.btn_stop_stream, 1, 3)

        # Durum
        self.status_label = QLabel("Hazır.")
        self.status_label.setStyleSheet("color: #0a0;")
        self.fps_label = QLabel("RX FPS: 0.0")

        status_row = QHBoxLayout()
        status_row.addWidget(QLabel("Durum:"))
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.fps_label)

        # Sohbet alanı
        chat_box = QGroupBox("Sohbet Geçmişi")
        chat_layout = QVBoxLayout()
        chat_box.setLayout(chat_layout)

        self.chat_view = QTextEdit()
        self.chat_view.setReadOnly(True)
        self.chat_view.setPlaceholderText("Sohbet burada görünecek...")

        chat_input_row = QHBoxLayout()
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Mesaj Yazın...")
        self.btn_send_chat = QPushButton("Gönder")
        chat_input_row.addWidget(self.chat_input, 1)
        chat_input_row.addWidget(self.btn_send_chat)

        chat_layout.addWidget(self.chat_view, 1)
        chat_layout.addLayout(chat_input_row)

        left = QVBoxLayout()
        left.addWidget(conn_box)
        left.addWidget(stream_box)
        left.addWidget(chat_box, 1)
        left.addLayout(status_row)

        main = QHBoxLayout()
        main.addLayout(left, 0)
        main.addWidget(self.video_label, 1)

        root.setLayout(main)

        # Signals
        self.btn_server.clicked.connect(self.on_start_server)
        self.btn_client.clicked.connect(self.on_connect_client)
        self.btn_start_stream.clicked.connect(self.on_start_stream)
        self.btn_stop_stream.clicked.connect(self.on_stop_stream)
        self.btn_send_chat.clicked.connect(self.on_send_chat)
        self.chat_input.returnPressed.connect(self.on_send_chat)

    def _set_status(self, text: str) -> None:
        self.status_label.setText(text)
        if "hata" in text.lower() or "kesildi" in text.lower():
            self.status_label.setStyleSheet("color: #c00;")
        else:
            self.status_label.setStyleSheet("color: #0a0;")

    def _show_error(self, title: str, message: str) -> None:
        QMessageBox.critical(self, title, message)

    def on_start_server(self) -> None:
        bind_ip = self.bind_ip_edit.text().strip() or "0.0.0.0"
        port = int(self.port_spin.value())
        try:
            self.net.start_server(bind_ip, port)
        except OSError as e:
            self._show_error("Sunucu Hatası", f"Sunucu başlatılamadı:\n{e}")

    def on_connect_client(self) -> None:
        ip = self.ip_edit.text().strip()
        port = int(self.port_spin.value())
        if not ip:
            self._show_error("Giriş Hatası", "Sunucu IP alanı boş olamaz.")
            return
        try:
            self.net.connect_to_server(ip, port)
        except (OSError, ValueError) as e:
            self._show_error("Bağlantı Hatası", f"Sunucuya bağlanılamadı:\n{e}")

    def _append_chat(self, who: str, text: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.chat_view.append(f"[{ts}] <b>{who}:</b> {text}")

    def _on_incoming_text(self, text: str) -> None:
        self._append_chat("Karşı", text)

    def on_send_chat(self) -> None:
        text = (self.chat_input.text() or "").strip()
        if not text:
            self._set_status("Boş mesaj gönderilemez.")
            return
        if not self.net.is_connected():
            self._set_status("Mesaj gönderilemedi: bağlantı yok.")
            return
        try:
            self.msg_agent.send_text(text)
        except Exception as e:
            self._show_error("Mesaj Hatası", str(e))
            return
        self._append_chat("Ben", text)
        self.chat_input.clear()

    def on_start_stream(self) -> None:
        # Gönderici tarafını başlat
        if self.net._conn_sock is None:
            self._show_error("Yayın Hatası", "Önce 'İstemci Bağlan' ile sunucuya bağlanın.")
            return

        # Eski pipeline varsa durdur
        self.on_stop_stream()

        self.capture_stop = threading.Event()
        self.proc_stop = threading.Event()

        fps = int(self.fps_spin.value())
        quality = int(self.quality_spin.value())

        self.capture_agent = CaptureAgent(
            out_queue=self.capture_q,
            stop_event=self.capture_stop,
            fps=fps,
            size=(DEFAULT_WIDTH, DEFAULT_HEIGHT),
            camera_index=0,
        )
        self.proc_agent = ProcessingAgent(
            in_queue=self.capture_q,
            out_queue=self.send_q,
            stop_event=self.proc_stop,
            jpeg_quality=quality,
        )

        self.capture_agent.start()
        self.proc_agent.start()

        try:
            self.net.start_sending(self.send_q)
        except Exception as e:
            self._show_error("Yayın Hatası", f"Yayın başlatılamadı:\n{e}")
            return

        # Kamera açılmadıysa kısa süre sonra stop_event set olur
        time.sleep(0.05)
        if self.capture_stop.is_set():
            self._show_error("Kamera Hatası", "Kamera bulunamadı veya açılamadı.")
            self.on_stop_stream()
            return

        self._set_status("Yayın başladı (istemci).")

    def on_stop_stream(self) -> None:
        if self.capture_agent is not None:
            self.capture_agent.stop()
        self.capture_stop.set()
        self.proc_stop.set()

        # Kuyrukları boşalt (birikmeyi engelle)
        try:
            while True:
                self.capture_q.get_nowait()
        except queue.Empty:
            pass
        try:
            while True:
                self.send_q.get_nowait()
        except queue.Empty:
            pass

        self.capture_agent = None
        self.proc_agent = None
        self._set_status("Yayın durduruldu.")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        try:
            self.on_stop_stream()
            self.net.stop_all()
            self.msg_stop.set()
        finally:
            event.accept()

    def _refresh_view(self) -> None:
        frame = self.net.latest_frame()
        if frame is None:
            return

        self._frame_counter += 1
        now = time.perf_counter()
        dt = now - self._last_fps_ts
        if dt >= 1.0:
            self._rx_fps = self._frame_counter / dt
            self._frame_counter = 0
            self._last_fps_ts = now
            self.fps_label.setText(f"RX FPS: {self._rx_fps:.1f}")

        qimg = bgr_to_qimage(frame)
        pix = QPixmap.fromImage(qimg)
        self.video_label.setPixmap(pix.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio))


def main() -> None:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
