"""
.. module:: MeanPartition

MeanPartition
*************

:Description: MeanPartition

    

:Authors: bejar
    

:Version: 

:Created on: 10/02/2015 9:40 

"""

__author__ = 'bejar'

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, v_measure_score
from sklearn.manifold import MDS, TSNE, SpectralEmbedding


class MeanPartitionClustering(BaseEstimator, ClusterMixin, TransformerMixin):
    """Consensus Clustering Algorithm based on the estimation of the mean partition
    """

    def __init__(self, n_clusters, base='kmeans', n_components=10, cdistance='ANMI', trans='spectral', n_neighbors=5):
        self.n_clusters = n_clusters
        self.base = base
        self.n_components = n_components
        self.trans = trans
        self.cdistance = cdistance
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        """
        Clusters the examples and obtains the consensus embedding

        :param X:
        :param y: optional reference partition to include among the partitions
        :return: self
        """
        baseclust = []
        sources = []
        if y is not None:
            baseclust.append(y)
            sources.append('r')
        if self.base == 'kmeans':
            km = KMeans(n_clusters=self.n_clusters, n_init=1)
        else:
            raise ValueError("Base clustering '%s' is not implemented" % self.base)

        for i in range(self.n_components):
            km.fit(X)
            baseclust.append(km.labels_)
            sources.append('b')

        if self.cdistance == 'ANMI':
            dfun = adjusted_mutual_info_score
        elif self.cdistance == 'ARAND':
            dfun = adjusted_rand_score
        elif self.cdistance == 'vmeasure':
            dfun = v_measure_score
        else:
            raise ValueError("Distance '%s' is not implemented" % self.cdistance)

        mdist = np.zeros((len(baseclust), len(baseclust)))
        for i in range(len(baseclust) - 1):
            for j in range(i + 1, len(baseclust)):
                mdist[i, j] = dfun(baseclust[i], baseclust[j])
                mdist[j, i] = mdist[i, j]

        if self.trans == 'MDS':
            embed = MDS(dissimilarity='precomputed')
        elif self.trans == 'TNE':
            embed = TSNE(metric='precomputed')
        elif self.trans == 'spectral':
            embed = SpectralEmbedding(affinity='precomputed', n_neighbors=self.n_neighbors)
        else:
            raise ValueError("Transform '%s' is not implemented" % self.trans)

        self.embedding_ = embed.fit_transform(mdist)
        self.partition_sources_ = sources

        return self
