"""OCC-WAM adapter preserving the shared NAVSIM input and scoring contracts."""

from galadrive.evaluation.navsim_agent import GaLaDriveAgent, install_token_context


class OCCWAMAgent(GaLaDriveAgent):
    """Use current eight-camera inputs without Gaussian model dependencies."""

    def name(self):
        return "OCC-WAM"

    def initialize(self):
        from occ_wam.pipeline import OCCWAM

        install_token_context()
        if self.pipeline is None:
            self.pipeline = OCCWAM.from_config(
                self.model_config, device=self.device_name, planning_only=not self.load_decoder,
            )
        self.eval()
