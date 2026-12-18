================================================================================
MD TRAJECTORY ANALYSIS REPORT
================================================================================

Plan Overview: Execute a series of combined‑analysis tools to generate overlay plots and statistics for RMSD, RMSF, RG, COM distance, DCCM differences, and DSSP evolution across the eight simulations, then compile the results into a consolidated report.
Total Steps: 9
Completed: 3
Issues: 3
Warnings: 7

================================================================================
RESULTS SUMMARY
================================================================================

COMBINED_RMSD/RMSF/RG:

COM_DISTANCE_OVERLAY_(HOLO_ONLY):

DCCM_APO_VS_HOLO_COMPARISON:
  Generated 4 per-protein DCCM apo/holo plot(s)

================================================================================
ISSUES ENCOUNTERED
================================================================================
  • Active‑Site RMSF Bar Plot (Apo vs Holo): Tool execution error: 'residue_start'
  • DSSP Whole‑Protein Analysis: Trajectory file not found: /home/akp66103/workspace/simagent/tutorial/pseudo_apo_holo/p21860/md.xtc
  • DSSP Active‑Site Analysis: Trajectory file not found: /home/akp66103/workspace/simagent/tutorial/pseudo_apo_holo/p21860/md.xtc

================================================================================
WARNINGS
================================================================================
  • COM Distance Statistics: data_files and labels must have the same length
  • Overlay DSSP Whole‑Protein: No plottable data in any input file
  • Overlay DSSP Active‑Site: No plottable data in any input file
  • Required analysis artifacts are on disk; remaining step errors are non-blocking
  • non-blocking after overlays: Active‑Site RMSF Bar Plot (Apo vs Holo): Tool execution error: 'residue_start'
  • non-blocking after overlays: DSSP Whole‑Protein Analysis: Trajectory file not found: /home/akp66103/workspace/simagent/tutorial/pseudo_apo_holo/p21860/md.xtc
  • non-blocking after overlays: DSSP Active‑Site Analysis: Trajectory file not found: /home/akp66103/workspace/simagent/tutorial/pseudo_apo_holo/p21860/md.xtc

================================================================================
