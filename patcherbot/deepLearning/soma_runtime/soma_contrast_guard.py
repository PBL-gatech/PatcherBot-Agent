"""Frame-local optical eligibility, independent of visual association and motor dispatch."""
import math

if __package__:
    from .contrast_roi import soma_contrast
else:
    from contrast_roi import soma_contrast


class SomaContrastGuard:
    """A trusted same-cell Search seed sets the polarity and contrast scale."""
    def __init__(self,minimum_fraction=.70):
        self.minimum_fraction=float(minimum_fraction)
        if not math.isfinite(self.minimum_fraction) or self.minimum_fraction<=0:
            raise ValueError("Minimum contrast fraction must be finite and positive")
        self.reset()

    def reset(self):
        self.reference=None

    def confirm(self,gray,visual,*,same_cell_confirmed):
        if not same_cell_confirmed or visual.get("status")!="target":
            return False
        value=soma_contrast(gray,visual.get("mask"),visual.get("origin_xy"))
        return self.confirm_value(value,same_cell_confirmed=True)

    def confirm_value(self,value,*,same_cell_confirmed):
        """Refresh the same-cell reference using contrast already measured on its exact frame."""
        if not same_cell_confirmed or value is None or not math.isfinite(value) or abs(value)<.5:
            return False
        self.reference=float(value)
        return True

    def evaluate(self,gray,visual):
        value=None
        ratio=None
        if visual.get("status")!="target" or visual.get("xy") is None:
            reason="visual hold"
        elif self.reference is None:
            reason="unverified seed contrast"
        else:
            value=soma_contrast(gray,visual.get("mask"),visual.get("origin_xy"))
            ratio=value/self.reference if value is not None else None
            reason="optical contrast verified" if ratio is not None and ratio>=self.minimum_fraction else "soma contrast changed"
        return dict(optical_eligible_xy=visual["xy"] if reason=="optical contrast verified" else None,
                    contrast=value,seed_contrast=self.reference,contrast_ratio=ratio,contrast_reason=reason)
