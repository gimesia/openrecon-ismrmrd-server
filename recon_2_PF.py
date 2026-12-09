"""MRD server module for the 26-12-10 session protocol 2_PF: partial Fourier 0.75 (homodyne).

Accepts the protocols (= .seq stems) "2_PF", "5_PF_ICE". For now it audits the stream against the
.seq (expected vs received, logged and saved) and sends a preview series; see pulseq_session.py.
The reconstruction will follow the offline reference
OpenReco-repo/scanner_sessions/26-12-10/recon/recon_2_PF.py (not ported yet).

Client test: python client.py data/pulseq_mock/mock_2_PF.mrd -p 9020 -c recon_2_PF -o data/pulseq_mock/out_2_PF.mrd
"""

import pulseq_session

SEQ_STEMS = ("2_PF", "5_PF_ICE")
OFFLINE_REFERENCE = "OpenReco-repo/scanner_sessions/26-12-10/recon/recon_2_PF.py"


def process(connection, config, mrdHeader) -> None:
    """Audit the measurement against the .seq and send the preview."""
    pulseq_session.process(connection, config, mrdHeader, SEQ_STEMS, OFFLINE_REFERENCE)
