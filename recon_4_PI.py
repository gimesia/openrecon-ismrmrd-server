"""MRD server module for the 26-12-10 session protocol 4_PI: in-plane acceleration R = 2 (GRAPPA).

Accepts the protocols (= .seq stems) "4_PI", "7_PI_ICE". For now it audits the stream against the
.seq (expected vs received, logged and saved) and sends a preview series; see pulseq_session.py.
The reconstruction will follow the offline reference
OpenReco-repo/scanner_sessions/26-12-10/recon/recon_4_PI.py (not ported yet).

Client test: python client.py data/pulseq_mock/mock_4_PI.mrd -p 9020 -c recon_4_PI -o data/pulseq_mock/out_4_PI.mrd
"""

import pulseq_session

SEQ_STEMS = ("4_PI", "7_PI_ICE")
OFFLINE_REFERENCE = "OpenReco-repo/scanner_sessions/26-12-10/recon/recon_4_PI.py"


def process(connection, config, mrdHeader) -> None:
    """Audit the measurement against the .seq and send the preview."""
    pulseq_session.process(connection, config, mrdHeader, SEQ_STEMS, OFFLINE_REFERENCE)
