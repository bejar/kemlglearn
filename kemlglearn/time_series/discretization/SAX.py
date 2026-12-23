"""
.. module:: SAX

SAX
*************

:Description: SAX

    

:Authors: bejar
    

:Version: 

:Created on: 18/03/2015 13:49 

"""

import numpy as np
from scipy.stats import norm

__author__ = 'bejar'


class SAX:
    """
    Sax representation of the time series
    """

    def __init__(self, window_length=100, step=1, word_length=10, voc_size=3):
        self.window_length = window_length
        self.step = step
        self.word_length = word_length
        self.voc_size = voc_size
        self.intervals = norm.ppf(np.arange(self.voc_size)/float(self.voc_size))

    def transform(self, X):
        """
        Computes the SAX representation for a vector of data
        The data is normalized before transformation

        Beware: If length is not a divisor of the vector size, some data
        points at the end will be ignored

        The intervals for the discretization are computed on every call
        :param length: Length of the word
        :param voc: Length of the vocabulary
        :param intervals: list with the breakpoints of the discretization
                          if the parameter does not exist the intervals are
                          computed, but this is inefficient
        :return: a vector with length values in the range [-voc//2,voc//2]
        """

        nwin = ((X.shape[0]-self.window_length)//self.step) + 1
        res = np.zeros((nwin, self.word_length))

        for w in range(nwin):
            chunk = X[w*self.step: (w*self.step) + self.window_length]
            res[w] = self._SAX_function(chunk, self.word_length, self.voc_size, self.intervals)
        return res

    @staticmethod
    def _SAX_function(data, length, voc, intervals):
        """
        Computes the SAX representation for a vector of data
        The data is normalized before transformation

        Beware: If length is not a divisor of the vector size, some data
        points at the end will be ignored

        The intervals for the discretization are computed on every call
        :param length: Length of the wore
        :param voc: Length of the vocabulary
        :param intervals: list with the breakpoints of the discretization
                          if the parameter does not exist the intervals are
                          computed, but this is inefficient
        :return: a vector with length values in the range [-voc//2,voc//2]
        """
        index = np.zeros(length)
        data = data - data.mean(0)
        data = np.nan_to_num(data / data.std(0))
        step = int(data.shape[0] / length)
        for i in range(length):
            mr = np.mean(data[i*step:(i*step)+step])
            j = voc - 1
            while mr < intervals[j]:
                j -= 1
            index[i] = j - int(voc/2)
        return index
