import json
import warnings

import numpy as np

RANDOM_SEED = 0

def ignore_warnings(func):
    """Decorator: suppress all warnings inside the function"""
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return func(*args, **kwargs)
    return wrapper


class JSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.bool_)):
            return bool(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return super().default(obj)


def block_wrapper(input_object, s='=', block_width=80):
    str_input = str(input_object)
    if not str_input.endswith('\n'):
        str_input += '\n'
    return '\n' + s * block_width + '\n' + str_input + s * block_width + '\n'


def change_digits_in_nested_dict(input_dict, digits=4):
    output_dict = {}
    for k, v in input_dict.items():
        if isinstance(v, float):
            output_dict[k] = f'{round(v, digits):.{digits}f}'
        elif isinstance(v, dict):
            output_dict[k] = change_digits_in_nested_dict(v, digits=digits)
        else:
            output_dict[k] = v
    return output_dict


def print_k_v_line_with_dashed_line(key, value, width_before_value=60, dash='-', digits=4):
    '''
    Print a key-value pair with a dashed line in between, like: {k} ---...--- {v}
    The output is formatted to fit within the specified width.
    '''
    key_str = str(key)
    value_str = str(change_digits_in_nested_dict(value, digits=digits))
    available_space = width_before_value - len(key_str) - 5  # 5 for ' --- '
    if available_space < 0:
        print(f'{key_str} {dash * 3} {value_str}')
    else:
        dashed_line = dash * available_space
        print(f'{key_str} {dash * 3}{dashed_line} {value_str}')
