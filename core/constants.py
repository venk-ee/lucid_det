"""Shared constants."""

# Official RTMDet uses SyncBN with default eps (1e-5); we use BatchNorm2d
# (eval-equivalent), so only eps is borrowed.
RTMDET_BN_EPS = 1e-5
