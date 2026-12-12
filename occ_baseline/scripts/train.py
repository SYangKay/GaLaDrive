#!/usr/bin/env python3
"""Train an occupancy baseline stage or prepare WAM statistics from raw images."""
from galadrive.training.engine import main
from occ_wam.training import training_backend

if __name__ == "__main__":
    main(backend=training_backend())
