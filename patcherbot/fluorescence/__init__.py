"""Fluorescence imaging: ROIs around detected cells and dF/F traces inside them.

Hardware-free (devices are passed in) and, except ``viewer``, Qt-free, so the
same code serves the offline test bed
(experiments/Analysis/Fluorescence/FluorescenceROIViewer.py) and the Fluor
Connection Detection protocol in patch_gui.

    tiff_io      load / save TIFF movies (multi-page file or folder of frames)
    rois         suite2p-style ROI table (pixel lists; disks and masks alike)
    roi_sources  points from the cell detector -> disk or SAM-mask ROIs
    traces       reference image and raw fluorescence per ROI
    dff          dark offset, neuropil correction, baseline F0, dF/F
    export       write dff.csv / F_raw.csv / F0.csv / rois.json, reload ROIs
    ephys        holding-protocol current: load, align, bin to frames, correlate
    detect       suite2p-style ROI detection (sparsery); roi_quality: cell filter
    recorder     record every camera frame to an 8-bit TIFF during a protocol
    analysis     Analysis: one movie + ROIs + traces + correlations (no Qt)
    viewer       the viewer window (Qt), used by the test bed and patch_gui
    protocol     Fluor Connection Detection: recording + analysis around the DAQ
"""
