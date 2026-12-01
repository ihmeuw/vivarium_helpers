import collections
import re, yaml, datetime

import pandas as pd
import numpy as np


class FrozenAttributeMapping(collections.abc.Mapping):
    """Implementation of the Mapping abstract base class that
    stores mapping keys as object attributes. This is a convenience
    whose main purpose is to allow tab completion of mapping keys
    in an interactive coding environment.
    """

    def __init__(self, mapping=(), /, **kwargs):
        """Create a FrozenAttributeMapping object from a dictionary
        or other implementation of Mapping that maps keys to values.
        Dictionary keys become object attributes that store the
        corresponding dictionary values.

        The constructor works the same way as for dictionaries:

        class FrozenAttributeMapping(**kwargs)
        class FrozenAttributeMapping(mapping, **kwargs)
        class FrozenAttributeMapping(iterable, **kwargs)

        See the Python documentation for more details:
        https://docs.python.org/3/library/stdtypes.html#dict

        The keys in `mapping` must be valid Python variable names
        (this is not enforced in the constructor, but bad variable
        names will cause problems when trying to access the values
        via attributes).
        """
        # Passing () by default for mapping results in the same
        # behavior as dictionaries for any argument combination
        self.__dict__ = dict(mapping, **kwargs)

    def __getitem__(self, key):
        return self.__dict__[key]

    def __iter__(self):
        return iter(self.__dict__)

    def __len__(self):
        return len(self.__dict__)

    def to_dict(self):
        return dict(self.__dict__)

    def vars(self):
        # Does the same thing as `to_dict`
        return vars(self)

    # Overrides default implementation in abc.Mapping
    def keys(self):
        return self.__dict__.keys()


class AttributeMapping(FrozenAttributeMapping, collections.abc.MutableMapping):
    """The constructor works the same way as for dictionaries:

    class AttributeMapping(**kwargs)
    class AttributeMapping(mapping, **kwargs)
    class AttributeMapping(iterable, **kwargs)

    See the Python documentation for more details:
    https://docs.python.org/3/library/stdtypes.html#dict
    """

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def __delitem__(self, key):
        del self.__dict__[key]


def _ensure_iterable(colnames, default=None):
    """Wrap a single column name in a list, or return colnames unaltered if it's already a list of column names.
    If colnames is None, its value will first be set to the default value (e.g. pass `default=[]` to default to
    an empty list when colnames is None).
    """

    def method1(colnames):
        """Method 1 (doesn't depend on df): Assume that if colnames has a type that is in a list of
        allowed iterable types, then it is an iterable of column names, and otherwise it must be a single
        column name.
        """
        # TODO: Maybe add pd.Categorical to the allow list?
        if not isinstance(colnames, (list, pd.Index, range, zip)):
            colnames = [colnames]
        return colnames

    if colnames is None:
        colnames = default
    return method1(colnames)  # Go with the most restrictive method for now


def _ensure_columns_not_levels(df, column_list=None):
    """Move Index levels into columns to enable passing index level names as well as column names."""
    if column_list is None:
        column_list = []
    if df.index.nlevels > 1 or df.index.name in column_list:
        df = df.reset_index()
    return df


def list_columns(*column_groups, default=None) -> list:
    """Retuns a single list of column names from an arbitrary number
    of lists of column names or single column names.

    For example, all of the following return ['a', 'b', 'c', 'd', 'e']:

    list_columns(['a', 'b', 'c', 'd', 'e'])
    list_columns('a', 'b', 'c', 'd', 'e')
    list_columns(['a', 'b'], ['c', 'd'], ['e'])
    list_columns('a', ['b', 'c'], 'd', ['e'])
    ...
    etc.
    """
    return [
        col
        for col_or_cols in column_groups
        for col in _ensure_iterable(col_or_cols, default=default)
    ]


def convert_to_variable_name(string):
    """Converts a string to a valid Python variable.
    Runs of non-word characters (regex matchs \W+) are converted to '_',
    and '_' is appended to the beginning of the string if the string
    starts with a digit (regex matches ^(?=\d)).

    Solution copied from here:
    https://stackoverflow.com/questions/3303312/how-do-i-convert-a-string-to-a-valid-variable-name-in-python
    """
    return re.sub("\W+|^(?=\d)", "_", string)


def column_to_ordered_categorical(df, colname, ordered_categories, inplace=False):
    """Converts the column `colname` of the DataFrame `df` to an orderd
    pandas Categorical. This is useful for automatically displaying
    unique column elements in a specified order in results tables or
    plots.
    """
    categorical = pd.Categorical(df[colname], categories=ordered_categories, ordered=True)
    if inplace:
        df[colname] = categorical
        return None
    else:
        return df.assign(**{colname: categorical})

def convert_to_categorical(
        df,
        include_cols=(),
        exclude_cols=(),
        exclude_dtypes=('float', 'category'),
        inplace=False
    ):
    """Convert all columns to pandas Categoricals except those with
    dtypes listed in `exclude_dtypes` (default 'float' and 'category')
    or those with names listed in `exclude_cols`. One can force a
    specific column to be converted, even it its dtype is listed in
    `exclude_dtypes`, by passing the column name to `include_cols`. It
    is not allowed to pass a column name both to `include_cols` and
    `exclude_cols`. Dtype conversion is performed in place if
    `inplace=True`.

    This method can save lots of memory, allowing loading and
    manipulating larger DataFrames.
    """
    if  len(set(include_cols).intersection(exclude_cols)) != 0:
        raise ValueError("A column can't be both included and excluded!")
    if not inplace:
        df = df.copy()
    for col in df:
        if (
            col in include_cols
            or (col not in exclude_cols
                and df[col].dtype not in exclude_dtypes)
        ):
            df[col] = df[col].astype('category')
    if not inplace:
        return df
    else:
        return None

def constant_categorical(value, length, dtype=None):
    """Create a pandas Categorical of the specified length with all
    values equal to `value`. Creates the Categorical directly from codes
    to avoid the unnecessarily large memory usage of creating a constant
    list or Series of `value` first.
    """
    if dtype != 'category':
        # If a non-categorical dtype was passed, use a dtype with a
         # single category when creating the Categorical from codes
        dtype = pd.CategoricalDtype([value])
    # Get the category code corresponding to value
    code = dtype.categories.get_loc(value)
    # NOTE: This could be made even more memory efficient by creating a
    # NumPy array with an integer dtype of the minimum necessary size --
    # that would require computing the minimum number of bits necessary
    # to represent the integers 0, 1, ..., len(dtype.categories) - 1.
    return pd.Categorical.from_codes(np.full(length, code), dtype=dtype)

def get_mean_lower_upper(described_data, colname_mapper={'mean':'mean', '2.5%':'lower', '97.5%':'upper'}):
        """
        Gets the mean, lower, and upper value from `described_data` DataFrame, which is assumed to have
        the format resulting from a call to DataFrame.describe().
        """
        return described_data[colname_mapper.keys()].rename(columns=colname_mapper).reset_index()

def lower(x, rank=0.025):
    return x.quantile(rank)

def upper(x, rank=0.975):
    return x.quantile(rank)

# Alternative strategy to the get_mean_lower_upper function above
def mean_lower_upper(df, axis=0, lower_rank=0.025, upper_rank=0.975):
    """Get mean, lower, and upper from a DataFrame or GroupBy object."""
    def lower(x): return x.quantile(lower_rank)
    def upper(x): return x.quantile(upper_rank)
    return df.agg(['mean', lower, upper], axis)

    def lower(x):
        return x.quantile(lower_rank)

    def upper(x):
        return x.quantile(upper_rank)

    return df_or_groupby.agg(["mean", lower, upper])


def aggregate_with_join(strings, sep="|"):
    """Combines an iterable of strings into a single string by calling
    sep.join(strings).
    """
    return sep.join(strings)

def print_memory_usage(df, label=''):
    """Print the memory usage of a dataframe in megabytes."""
    print(df.memory_usage(deep=True).sum() / 1e6, 'MB', label)

def load_yaml(stream):
    "Safe-load a yaml file into a dictionary."
    with open(stream, 'r') as yaml_stream:
        yaml_dict = yaml.safe_load(yaml_stream)
    return yaml_dict

class Timer:
    """Simple class to time code blocks using a context manager.
    Code modified from: https://stackoverflow.com/a/79354757/24446049
    """
    def __enter__(self):
        self._enter_time = datetime.datetime.now()

    def __exit__(self, *exc_args):
        self._exit_time = datetime.datetime.now()
        print(f"Elapsed time: {self._exit_time - self._enter_time}")

def current_time():
    print(datetime.datetime.now())

def lists_are_mutually_exclusive(lists):
    """Checks whether a collection of lists is mutually exclusive."""
    seen = set()
    for lst in lists:
        current_set = set(_ensure_iterable(lst))
        if not seen.isdisjoint(current_set):
            return False
        seen.update(current_set)
    return True
