"""Opt-in adapter for the pinned Carrot server on an existing CDC-NCM link.

No gadget/network provisioning. Interface and peer filtering are containment,
not cryptographic peer authentication; use only the dedicated, trusted cable.
"""
import json
import logging
import socket
import time

from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
from openpilot.selfdrive.modeld.jetlink.protocol import Msg

log = logging.getLogger(__name__)


def transport_class():
  # Import only after native_host has loaded the pinned server's package.
  from jetlink.transport.tcp import TcpTransport
  from jetlink.transport.base import LinkError

  class NcmServerTransport(ncm.NonblockingSocketIO, TcpTransport):
    error_type = LinkError

    def __init__(self, sock):
      super().__init__(sock)
      sock.setblocking(False)
      self.last_message = time.monotonic()

    def _fill(self, need, timeout):
      if need > (1 << 20) + 32:
        raise LinkError('NEXO NCM message exceeds 1 MiB limit')
      return super()._fill(need, timeout)

    def recv(self, timeout=None):
      # Bounds idle/partial-message peers that would occupy the single server
      # forever. The read-ahead worker calls this every 100 ms.
      if time.monotonic() - self.last_message >= 60:
        raise LinkError('NCM peer idle or incomplete message for 60 seconds')
      msg = super().recv(timeout=.1 if timeout is None else min(.1, timeout))
      self.last_message = time.monotonic()
      return msg

    def drain(self, timeout):
      # TCP is a fresh stream on reconnect. Upstream's bulk-oriented drain
      # resets its idle timer on incoming bytes and could pin this listener
      # forever after a malformed header from a continuously sending peer.
      self.close()

  return NcmServerTransport


def tcp_opener(iface):
  def create(args):
    if args.host != ncm.JETSON_ADDR or args.port != ncm.PORT:
      raise ValueError('NCM server must use the provisioned USB address and port')
    transport = transport_class()
    listener = None
    interface_index = None
    active_iface = iface
    last_error = ''

    def close():
      nonlocal listener, interface_index
      if listener is not None:
        listener.close()
      listener = interface_index = None

    def listen():
      nonlocal listener, interface_index, active_iface
      selected = ncm.host_interface(iface)
      ncm.require_usb_route(selected, ncm.JETSON_ADDR, ncm.COMMA_ADDR, host=True)
      index = socket.if_nametoindex(selected)
      candidate = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
      try:
        ncm.bind_device(candidate, selected)
        candidate.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        candidate.bind((args.host, args.port))
        candidate.listen(1)
        candidate.settimeout(1)
        if socket.if_nametoindex(selected) != index:
          raise ncm.LinkError('NCM interface changed while binding listener')
      except Exception:
        candidate.close()
        raise
      listener, interface_index, active_iface = candidate, index, selected

    def accept():
      nonlocal last_error
      conn = None
      try:
        # SO_BINDTODEVICE retains the old ifindex across USB re-enumeration.
        # Reopen only the listener, keeping the shared TensorRT engine loaded.
        if listener is not None and socket.if_nametoindex(active_iface) != interface_index:
          close()
        if listener is None:
          listen()
        conn, addr = listener.accept()
        if addr[0] != ncm.COMMA_ADDR:
          conn.close()
          return None
        try:
          ncm.require_usb_route(active_iface, ncm.JETSON_ADDR, ncm.COMMA_ADDR, host=True)
        except (OSError, ncm.LinkError) as exc:
          # A transient carrier/address/route loss is not a broken listener.
          # Reject this session before any protocol data, but preserve the
          # device-bound listener if its kernel interface identity is intact.
          # A replaced/removed interface still takes the full reopen path.
          if socket.if_nametoindex(active_iface) != interface_index:
            raise ncm.LinkError('NCM interface changed during route loss') from exc
          conn.close()
          conn = None
          detail = f'peer rejected; waiting for verified USB route: {exc}'
          if detail != last_error:
            log.warning('%s', detail)
            last_error = detail
          return None
        if socket.if_nametoindex(active_iface) != interface_index:
          raise ncm.LinkError('NCM interface changed before accepting peer')
        ncm.bind_device(conn, active_iface)
        result = transport(conn)
        result.peer = f'ncm:{active_iface}:{addr[0]}'
        last_error = ''
        return result
      except TimeoutError:
        return None
      except (OSError, ncm.LinkError) as exc:
        if conn is not None:
          conn.close()
        close()
        # Pinned _serve sleeps two seconds on None. Do not restart the GPU
        # service for a late NIC/address or spam identical network failures.
        detail = str(exc)
        if detail != last_error:
          log.warning('NCM listener waiting: %s', detail)
          last_error = detail
        return None
      except Exception:
        if conn is not None:
          conn.close()
        close()
        raise

    accept.close = close
    accept.waiting_detail = f'waiting for {ncm.COMMA_ADDR} on NCM {iface}'
    return accept
  return create


def session_class(base, contract, *, input_codec=None):
  """Disable upstream upload, power-off and Wi-Fi provisioning over TCP."""
  from jetlink.transport.base import LinkError
  allowed = {Msg.HELLO_REQ, Msg.ENGINE_REQ, Msg.INFER_REQ, Msg.STATE_REQ, Msg.PING, Msg.HUD, Msg.NAVI_MEDIA}

  from openpilot.selfdrive.modeld.jetlink import block_codec as codec
  selected = codec.select(input_codec)
  if selected is not None and (contract.warped_nbytes, contract.packed_nbytes) != (codec.IMAGE_BYTES, codec.MAX_BYTES - codec.IMAGE_BYTES):
    raise ValueError('unsupported native input contract')

  class NcmSession(base):
    _compressed = False

    def on_hello(self, msg):
      self._compressed = False
      if selected is not None and msg.payload.nbytes <= 4096:
        request = json.loads(bytes(msg.payload))
        self._compressed = isinstance(request, dict) and request.get(selected.capability) is True
      return super().on_hello(msg)

    def _send_json(self, msg_type, seq, obj, flags=0):
      if msg_type == Msg.HELLO_RESP and self._compressed:
        obj = {**obj, selected.capability: True}
      return super()._send_json(msg_type, seq, obj, flags)

    def _infer(self, loaded, msg):
      from jetlink import protocol as wire
      from jetlink.transport.base import Message
      if msg.payload.nbytes >= wire.INFER_REQ_SIZE and wire.unpack_infer_req(msg.payload)[1] & codec.FLAG:
        if not self._compressed:
          raise LinkError('unnegotiated native compressed frame')
        try:
          payload = selected.decode(msg.payload, loaded.spec.infer_req_nbytes - wire.INFER_REQ_SIZE)
        except ValueError as exc:
          raise LinkError('invalid native compressed request') from exc
        msg = Message(msg.msg_type, msg.seq, msg.flags, payload)
      return super()._infer(loaded, msg)

    def handle(self, msg):
      if msg.msg_type not in allowed:
        raise LinkError(f'unsupported NCM operation {msg.msg_type}')
      if msg.msg_type == Msg.ENGINE_REQ:
        try:
          value = json.loads(bytes(msg.payload))
          expected = (contract.sha256, contract.nbytes, contract.frame_skip)
          actual = (value['sha256'], value['nbytes'], value['frame_skip'])
          if actual != expected or type(value['nbytes']) is not int or type(value['frame_skip']) is not int:
            raise ValueError('model identity mismatch')
        except (ValueError, TypeError, KeyError) as exc:
          raise LinkError('NCM engine request does not match installed NEXO model') from exc
      return super().handle(msg)
  return NcmSession
