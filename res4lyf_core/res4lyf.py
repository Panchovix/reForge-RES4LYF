import logging

logger = logging.getLogger("RES4LYF")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[RES4LYF %(levelname)s] %(message)s"))
    logger.addHandler(_handler)
    logger.propagate = False
    logger.setLevel(logging.WARNING)


def is_debug_logging_enabled():
    return logger.isEnabledFor(logging.DEBUG)


def get_display_sampler_category():
    return False


def get_config_value(setting, default=None):
    return default


def RESplain(*args, level="info", debug=None):
    if debug is not None:
        if isinstance(debug, bool):
            level = "debug" if debug else "info"
        else:
            level = str(debug).lower()
    elif isinstance(level, bool):
        level = "debug" if level else "info"
    else:
        level = str(level).lower()

    if not args:
        return

    log_level = {
        "debug": logging.DEBUG,
        "info": logging.INFO,
        "warning": logging.WARNING,
        "error": logging.ERROR,
        "critical": logging.CRITICAL,
    }.get(level, logging.INFO)

    if logger.isEnabledFor(log_level):
        logger.log(log_level, " ".join(str(a) for a in args))
