# SPDX-License-Identifier: Apache-2.0

from .communication_op import *
from .parallel_state import *
from .utils import *


# Stub for get_ep_group (expert parallel group)
def get_ep_group():
    """Stub for expert parallel group - returns None for single-GPU setups."""
    return None

