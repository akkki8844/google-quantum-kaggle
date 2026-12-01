"""Run the official kaggle CLI with TLS ALPN turned off.

Since 2026-12-01 api.kaggle.com answers 404 to every request on a TLS connection that offers ALPN "http/1.1"
(urllib3 always offers it; plain http.client and curl here do not), so every authenticated CLI call fails with
"Authentication required". Emptying urllib3's ALPN list restores normal behaviour.
Usage: .venv/Scripts/python.exe tools/kcli.py <kaggle CLI arguments>
"""
import sys
import urllib3.util.ssl_ as u
u.ALPN_PROTOCOLS = []
from kaggle.cli import main
sys.argv[0] = "kaggle"
sys.exit(main())
