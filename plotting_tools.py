from collections import defaultdict
from typing import Iterable, TypedDict, Sequence, Callable
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import animation
from sklearn.base import clone
from scipy.interpolate import UnivariateSpline

class Frame:
    """
    I'm only doing this because I don't know how to nest defaultdicts
    """
    __opts = ['lines', 'vlines', 'fillbetweens']
    def __init__(self, data: dict | None = None):
        self.__data = defaultdict(dict)
        if not not data:
            self.__data.update({
                k: data[k]
                for k in data.keys()
                if k in self.__opts
            })
    
    def __getitem__(self, name: str|int|float) -> dict:
        return self.__data[name]
    
    def __setitem__(self, name: str|int|float, value: dict) -> None:
        assert name in self.__opts, f"{name} not a valid key"
        self.__data[name] = value
    
    def items(self) -> tuple:
        return tuple(self.__data.items())
    
    def keys(self):
        return self.__data.keys()
    
    def values(self):
        return self.__data.values()


class BaseAnimator:
    def __init__(self, verbose: bool = False):
        self.__verbose = verbose
        self.reset()
    
    @property
    def verbose(self):
        return self.__verbose
    
    def reset(self):
        self.__fig_ = dict()
        self.__fig = None
        self.__ax = None
        self.__title = ""
        self.__xlabel = ""
        self.__ylabel = ""
        self.__animation = None
        self.__frames = defaultdict(Frame)
        self.__xrange = (0,0)
        self.__yrange = (0,0)
        self.__xaxis = list()
    
    @property
    def frames_idx(self) -> list:
        return list(self.__frames.keys())
    
    @property
    def title(self) -> str:
        return self.__title
    
    @property
    def xlabel(self) -> str:
        return self.__xlabel
    
    @property
    def ylabel(self) -> str:
        return self.__ylabel
    
    @property
    def xaxis(self) -> list:
        return self.__xaxis
    
    def set_title(self, title):
        self.__title = title
    
    def set_xlabel(self, xlabel):
        self.__xlabel = xlabel
    
    def set_ylabel(self, ylabel):
        self.__ylabel = ylabel
    
    @property
    def animation(self):
        return self.__animation
    
    def __expand_axes(self, data: pd.Series) -> None:
        xrange = data.index.min(), data.index.max()
        yrange = data.min(), data.max()
        self.__xrange = (
            min(self.__xrange[0], xrange[0]),
            max(self.__xrange[1], xrange[1])
        )
        self.__yrange = (
            min(self.__yrange[0], yrange[0]),
            max(self.__yrange[1], np.round(yrange[1]*1.05))
        )
        self.__xaxis = list(set(self.__xaxis + data.index.tolist()))
        self.__xaxis.sort()
    
    def get_plot_data(self, data):
        plot_data = pd.Series(index=self.__xaxis)
        plot_data.loc[data.index] = data
        return plot_data
    
    def add_line(
            self,
            frame_idx: int|float,
            label: str,
            data: pd.Series,
            expand: bool = True,
            **kwargs
    ) -> None:
        self.__frames[frame_idx]['lines'].update({
            label: dict(data=data, label=kwargs.pop('label', label), **kwargs)
        })
        if expand:
            self.__expand_axes(data)
    
    def __load_line(self, label, line_dict) -> None:
        assert self.__ax is not None, "Plot must be activated before loading layers"
        line_dict = line_dict.copy()
        if (data := line_dict.pop('data', None)) is None:
            print(f"Key [data] not available for line {data}")
            return
        data = self.get_plot_data(data)
        if label in self.__fig_.keys():
            self.__fig_[label].set_ydata(data)
            return
        if self.verbose:
            print(f"Adding line for {label} with label {label} and kwargs {line_dict}")
        self.__fig_[label], = self.__ax.plot(
            data,
            label=line_dict.pop('label', label),
            **line_dict
        )
    
    def __load_lines(self, lines: dict[str, dict]) -> None:
        for label, line_dict in lines.items():
            self.__load_line(label, line_dict)
    
    def add_vline(
            self,
            frame_idx: int|float,
            label: str,
            **kwargs
    ) -> None:
        data = kwargs.get('data', kwargs.get('x'))
        if (type(data) not in (int, float)):
            raise TypeError(f"Type {type(data)} invalid for data input")
        if 'x' in list(kwargs.keys()):
            kwargs['data'] = kwargs.pop('x')
        self.__frames[frame_idx]['vlines'].update({
            label: kwargs
        })
    
    def __load_vline(self, label, line_dict) -> None:
        assert self.__ax is not None, "Plot must be activated before loading layers"
        line_dict = line_dict.copy()
        if (vert := line_dict.pop('data', None)) is None:
            print(f"Key [data] (x loc) not available for vline {label}")
            return
        if label in self.__fig_.keys():
            vert = vert if isinstance(vert, Iterable) else [vert]
            self.__fig_[label].set_xdata(vert)
            return
        self.__fig_[label] = self.__ax.axvline(
            vert,
            label=line_dict.pop('label', label),
            **line_dict
        )
    
    def __load_vlines(self, vlines: dict[str, dict]) -> None:
        for label, line_dict in vlines.items():
            self.__load_vline(label, line_dict)

    def add_fillbetween(
            self,
            frame_idx: int|float,
            label: str,
            data: pd.DataFrame,
            **kwargs
    ) -> None:
        self.__frames[frame_idx]['fillbetweens'].update({
            label: dict(data=data, label=label, **kwargs)
        })
        self.__expand_axes(data.max(axis=1))
    
    def __load_fillbetween(self, label, fb_dict) -> None:
        assert self.__ax is not None, "Plot must be activated before loading layers"
        fb_dict = fb_dict.copy()
        if (df := fb_dict.pop('data', None)) is None:
            print(f"Key [data] not available for fillbetween {label}")
            return
        if ('lower' not in df.columns) or ('upper' not in df.columns):
            print(f"Columns [lower] and [upper] must be in data for fillbetween {label}")
            return
        dummy = self.__ax.fill_between(
                df.index,
                df['lower'],
                df['upper'],
                label = fb_dict.pop('label', label),
                **fb_dict
            )
        if label in self.__fig_.keys():
            paths = dummy.get_paths()[0]
            dummy.remove()
            self.__fig_[label].set_paths([paths.vertices])
            return
        self.__fig_[label] = dummy

    def __load_fillbetweens(self, fillbetweens: dict[str, dict]) -> None:
        assert self.__ax is not None, "Plot must be activated before loading layers"
        for label, fb_dict in fillbetweens.items():
            self.__load_fillbetween(label, fb_dict)
            
    
    def __load_layers(self, frame_idx) -> tuple:
        for k, layer in self.__frames[frame_idx].items():
            match k:
                case 'lines':
                    self.__load_lines(layer)
                case 'vlines':
                    self.__load_vlines(layer)
                case 'fillbetweens':
                    self.__load_fillbetweens(layer)
                case _:
                    print(f"No Layering available for layer {k}")
        return tuple(self.__fig_.values())
    
    def plot_init(self):
        self.__fig, self.__ax = plt.subplots()
        self.__ax.set(
            xlim=self.__xrange,
            ylim=self.__yrange,
            xlabel=self.xlabel,
            ylabel=self.ylabel,
            title=self.title
        )
        self.__load_layers(self.frames_idx[0])
        self.__ax.legend(loc='upper left')
    
    def animate(self, interval: int = 200):
        self.plot_init()
        assert self.__fig is not None, "Plot init broke"
        self.__animation = animation.FuncAnimation(
            fig=self.__fig,
            func=self.__load_layers,
            frames=self.frames_idx[1:],
            interval=interval
        )
    
    def save_gif(self, file_name: str) -> None:
        if not self.animation:
            raise ValueError("No animation available")
        self.animation.save(file_name, writer='pillow')
        print(f"Animation written to {file_name}")


def agg_scan(
        x: np.ndarray|pd.Series,
        y: np.ndarray|pd.Series,
        agg_fn: Callable = np.mean,
        bw: float = .1,
        scatter_alpha: float = 0.3,
        return_values: bool = False,
        ax = plt,
        **kwargs
) -> tuple[np.ndarray, np.ndarray] | None:
    if type(x) is pd.Series:
        x = x.to_numpy()
    if type(y) is pd.Series:
        y = y.to_numpy()
    ax.scatter(x, y, color='gray', alpha=scatter_alpha)
    xx = np.arange(x.min(), x.max(), (bw/10*(x.max()-x.min())))
    xxd = np.ndarray(len(xx))
    bbw = int(1/bw)
    xxd[:-bbw] = xx[bbw:]
    xxd[-bbw:] = xx[-1]
    xxd = np.column_stack([xx,xxd])
    yy = np.apply_along_axis(
        lambda _x: agg_fn(y[(_x[0]<=x)&(x<=_x[1])]),
        1,
        xxd
    )
    ax.plot(xx, yy)
    if return_values:
        return xx, yy


def mean_scan(
        x: np.ndarray|pd.Series,
        y: np.ndarray|pd.Series,
        bw: float = .1,
        scatter_alpha: float = 0.3,
        **kwargs
) -> tuple[np.ndarray, np.ndarray] | None:
    return agg_scan(x, y, bw=bw, scatter_alpha=scatter_alpha, **kwargs)


def imprecision(p_hat: np.ndarray, y: np.ndarray, target_value = 1, bw=0.1):
    fn = lambda x: np.mean(x==target_value)
    yrange = y.min(), y.max()
    plt.plot(yrange,yrange, color='gray', linestyle='--')
    xx, yy = agg_scan(p_hat, y, fn, bw=bw, return_values=True)
    plt.xlabel('Expected Proportion')
    plt.ylabel('Approx. Actual Proportion')
    plt.title('Imprecision Plot')
    return xx, xx-yy


def over_under_plot(
        x: np.ndarray|pd.Series,
        y: np.ndarray|pd.Series,
        bw: float = .01,
        scatter_alpha: float = 0.3,
        **kwargs
) -> None:
    if type(x) is pd.Series:
        x = x.to_numpy()
    if type(y) is pd.Series:
        y = y.to_numpy()
    plt.scatter(x, y, color='gray', alpha=scatter_alpha)
    xx = np.arange(x.min(), x.max(), (bw*(x.max()-x.min())))
    yy = np.array([np.mean(y[x>=_x]) for _x in xx])
    plt.plot(xx, yy, color='green')
    yy = np.array([np.mean(y[x<=_x]) for _x in xx])
    plt.plot(xx, yy, color='purple')


def cat_mean_plot(
        cat: Sequence,
        num: Sequence,
        log: bool = False,
        alpha: float = 0.1,
        aggfunc: str | Callable = 'mean',
        ax = None
):
    if type(cat) is pd.Series:
        cat = cat.values
    if type(num) is pd.Series:
        num = num.values
    possible_cats, catloc = np.unique(cat, return_inverse=True)
    df = pd.DataFrame({'cat':catloc, 'num':num})
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(df.cat, df.num, alpha=alpha)
    ax.plot(df.groupby('cat')['num'].agg(aggfunc))
    ax.set_xticks(
        list(np.unique(catloc)),
        [str(pc) for pc in possible_cats]
    )
    if log:
        ax.set(yscale='log')
    return ax

