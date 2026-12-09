import launch

if not launch.is_installed("pywt"):
    try:
        launch.run_pip("install --no-deps PyWavelets", "PyWavelets for reForge-RES4LYF")
    except Exception:
        pass
