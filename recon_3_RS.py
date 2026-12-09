"""MRD server module for the 26-12-10 session protocol 3_RS: ramp sampling (readout regridding).

Accepts the protocols (= .seq stems) "3_RS", "6_RS_ICE", "6_RS_ICE_ROOS". For now it audits the stream against the
.seq (expected vs received, logged and saved) and sends a preview series; see pulseq_session.py.
The reconstruction will follow the offline reference
OpenReco-repo/scanner_sessions/26-12-10/recon/recon_3_RS.py (not ported yet).

Client test: python client.py data/pulseq_mock/mock_3_RS.mrd -p 9020 -c recon_3_RS -o data/pulseq_mock/out_3_RS.mrd
"""

import pulseq_session

SEQ_STEMS = ("3_RS", "6_RS_ICE", "6_RS_ICE_ROOS")
OFFLINE_REFERENCE = "OpenReco-repo/scanner_sessions/26-12-10/recon/recon_3_RS.py"


def process(connection, config, mrdHeader) -> None:
    """Audit the measurement against the .seq and send the preview."""
    pulseq_session.process(connection, config, mrdHeader, SEQ_STEMS, OFFLINE_REFERENCE)
