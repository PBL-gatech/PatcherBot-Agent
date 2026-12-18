"""Fluorescence imaging: ROIs around detected cells and dF/F traces inside them.

GUI-free and hardware-free so the same code serves the offline test bed
(experiments/Analysis/Fluorescence/FluorescenceROIViewer.py) and, later, a
fluorescence recording run alongside the patch protocols.

    tiff_io      load / save TIFF movies (multi-page file or folder of frames)
    rois         suite2p-style ROI table (pixel lists; disks and masks alike)
    roi_sources  points from the cell detector -> disk or SAM-mask ROIs
    traces       reference image and raw fluorescence per ROI
    dff          dark offset, neuropil correction, baseline F0, dF/F
    export       write dff.csv / F_raw.csv / F0.csv / rois.json, reload ROIs
"""
