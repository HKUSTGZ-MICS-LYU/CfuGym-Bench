"""Offline, one-connection SOCKS5 fixtures for both host proxy paths."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import ssl
import tempfile
import unittest
from unittest import mock

from cfubench import __main__ as cli, egress_proxy, llm_proxy, opencode, upstream


class SocksUpstreamTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'egress.sock'

    @contextmanager
    def server(self, handler, *, scheme='socks5h', auth=''):
        with socket.create_server(('127.0.0.1', 0)) as server, ThreadPoolExecutor(1) as pool:
            server.settimeout(3)

            def serve():
                conn, _ = server.accept()
                with conn, conn.makefile('rb') as reader:
                    conn.settimeout(3)
                    self.assertEqual(reader.read(1), b'\x05')
                    methods = reader.read(reader.read(1)[0])
                    self.assertIn(2 if auth else 0, methods)
                    conn.sendall(b'\x05\x02' if auth else b'\x05\x00')
                    handler(reader, conn)

            result = pool.submit(serve)
            url = f'{scheme}://{auth}127.0.0.1:{server.getsockname()[1]}'
            with mock.patch.dict(os.environ, CFUBENCH_SOCKS5=url):
                yield
            result.result(timeout=4)

    def tunnel(self, destination):
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(4)
            client.connect(str(self.path))
            client.sendall(b'CONNECT ' + destination + b' HTTP/1.1\r\n\r\nhello')
            client.shutdown(socket.SHUT_WR)
            with client.makefile('rb') as reply:
                return reply.read()

    def test_codex_allowlist_then_remote_dns_and_auth(self):
        def handle(reader, conn):
            self.assertEqual(reader.read(10), b'\x01\x03u@r\x04p:ss')
            conn.sendall(b'\x01\x00')
            self.assertEqual(reader.read(18), b'\x05\x01\x00\x03\x0bchatgpt.com\x01\xbb')
            conn.sendall(b'\x05\x00\x00\x01' + bytes(6))
            self.assertEqual(reader.read(5), b'hello')
            conn.sendall(b'world')

        with self.server(handle, auth='u%40r:p%3Ass@'), egress_proxy.EgressProxy(listen_sock=self.path) as proxy:
            self.assertNotIn('CFUBENCH_SOCKS5', opencode._docker_env())
            for target in (b'blocked.test:443', b'chatgpt.com:25', b'127.0.0.1:80'):
                self.assertIn(b'403 Forbidden', self.tunnel(target))
            self.assertIn(b'\r\n\r\nworld', self.tunnel(b'chatgpt.com:443'))
            audit = proxy.snapshot_audit()
            self.assertEqual(audit['allowed'], {'chatgpt.com:443': 1})
            self.assertEqual(len(audit['blocked']), 3)
            self.assertNotIn('p:ss', str(audit))
            self.assertNotIn('p%3Ass', str(audit))

    def test_llm_config_local_dns_and_http_request(self):
        def handle(reader, conn):
            self.assertEqual(reader.read(10), b'\x05\x01\x00\x01\x7f\x00\x00\x01\x1f\x90')
            conn.sendall(b'\x05\x00\x00\x01' + bytes(6))
            self.assertEqual(reader.readline(), b'POST /v1/responses HTTP/1.1\r\n')
            headers = []
            while (line := reader.readline()) not in (b'\r\n', b''):
                headers.append(line)
            self.assertIn(b'Host: localhost:8080\r\n', headers)
            self.assertEqual(reader.read(2), b'{}')
            conn.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}')

        with self.server(handle, scheme='socks5'):
            proxy = llm_proxy.LlmProxy(llm_cfg={'base_url': 'http://localhost:8080/v1', 'timeout': 3})
            self.assertEqual(proxy._upstream_request('responses', {})[0], 200)

    def test_auth_rejection_is_audited_without_direct_retry(self):
        def reject(reader, conn):
            self.assertEqual(reader.read(10), b'\x01\x03u@r\x04p:ss')
            conn.sendall(b'\x01\x01')

        with self.server(reject, auth='u%40r:p%3Ass@'), egress_proxy.EgressProxy(listen_sock=self.path) as proxy:
            self.assertIn(b'502 Bad Gateway', self.tunnel(b'chatgpt.com:443'))
            self.assertEqual(proxy.snapshot_audit()['connect_failed'], {'chatgpt.com:443': 1})

    def test_https_keeps_model_hostname_and_verification(self):
        def handle(reader, conn):
            self.assertEqual(reader.read(17), b'\x05\x01\x00\x03\x0amodel.test\x01\xbb')
            conn.sendall(b'\x05\x00\x00\x01' + bytes(6))
            self.assertEqual(reader.read(1), b'')  # no plaintext POST on TLS error

        def check_tls(context, sock, *, server_hostname):
            self.assertEqual(server_hostname, 'model.test')
            self.assertTrue(context.check_hostname)
            self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
            raise ssl.SSLCertVerificationError('fixture')

        with self.server(handle), mock.patch.object(ssl.SSLContext, 'wrap_socket', check_tls):
            proxy = llm_proxy.LlmProxy(llm_cfg={'base_url': 'https://model.test/v1', 'timeout': 3})
            with self.assertRaises(ssl.SSLCertVerificationError):
                proxy._upstream_request('responses', {})

    def test_direct_default_and_invalid_config_before_batch(self):
        with mock.patch.dict(os.environ, CFUBENCH_SOCKS5=''):
            self.assertIsNone(upstream.socks_connector())
        args = cli.parser().parse_args(['benchmark', '--preset', 'mini', '--agent', 'codex',
                                        '--auth-mode', 'host-login', '--model', 'test', '--cost-backend', 'vivado'])
        for url in ('http://secret:x@host:80', 'socks5://host:secret', 'socks5h://secret@host:1080',
                    'socks5://host:0', 'socks5://host', 'socks5h://host:1080/secret'):
            with self.subTest(url=url), mock.patch.dict(os.environ, CFUBENCH_SOCKS5=url):
                with self.assertRaisesRegex(ValueError, 'CFUBENCH_SOCKS5') as err:
                    cli.dispatch(args)
                self.assertNotIn('secret', str(err.exception))
