"""MRD server module for the 26-12-10 session protocol 1_Baseline: plain EPI, R = 1, full k-space.

Accepts the protocols (= .seq stems) "1_Baseline". For now it audits the stream against the
.seq (expected vs received, logged and saved) and sends a preview series; see pulseq_session.py.
The reconstruction will follow the offline reference
OpenReco-repo/scanner_sessions/26-12-10/recon/recon_1_Baseline.py (not ported yet).

Client test: python client.py data/pulseq_mock/mock_1_Baseline.mrd -p 9020 -c recon_1_Baseline -o data/pulseq_mock/out_1_Baseline.mrd
"""

import pulseq_session

SEQ_STEMS = ("1_Baseline",)
OFFLINE_REFERENCE = "OpenReco-repo/scanner_sessions/26-12-10/recon/recon_1_Baseline.py"


def process(connection, config, mrdHeader) -> None:
    """Audit the measurement against the .seq and send the preview."""
    pulseq_session.process(connection, config, mrdHeader, SEQ_STEMS, OFFLINE_REFERENCE)
