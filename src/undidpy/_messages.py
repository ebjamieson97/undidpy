###########################################################################################
# _messages.py: the package's error and warning classes, and the checks of arguments that #
# several functions share                                                                 #
###########################################################################################

import os
import sys
import warnings
from numbers import Number


class UndidError(ValueError):
    """An argument or the data cannot be used. A subclass of `ValueError`."""


class UndidWarning(UserWarning):
    """The category of every warning that the package gives. A subclass of `UserWarning`."""


_PACKAGE_FOLDER = os.path.dirname(os.path.abspath(__file__))


def warn(message):

    # Give an UndidWarning that points to the line of the user's code that called the package
    frame, level = sys._getframe(1), 2
    while frame.f_back is not None and os.path.dirname(os.path.abspath(frame.f_code.co_filename)) == _PACKAGE_FOLDER:
        frame, level = frame.f_back, level + 1
    warnings.warn(message, UndidWarning, stacklevel=level)


def join(items, separator=", "):

    # The items as strings, separated by commas
    return separator.join(str(item) for item in items)


def as_list(values):

    # A single value as a list of one, None as an empty list, and anything else as a list
    if values is None:
        return []
    if isinstance(values, (str, Number)):
        return [values]
    return list(values)


def label(value):

    # A name as text. Numbers without decimals are written without them, so 71.0 is "71".
    if isinstance(value, Number) and not isinstance(value, bool) and float(value).is_integer():
        value = int(value)
    return str(value).strip()


def check_option(value, name, options):

    # An argument that is one of several options
    chosen = value.strip().lower() if isinstance(value, str) else value
    if chosen not in options:
        raise UndidError(f"'{name}' must be one of: {join(options)}.")
    return chosen


def check_flag(value, name):

    # An argument that is True or False
    if value is not True and value is not False:
        raise UndidError(f"'{name}' must be either True or False.")
    return value
