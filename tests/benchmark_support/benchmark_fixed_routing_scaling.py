"""Controlled scaling benchmark for complete-link fixed-routing preparation."""

from __future__ import annotations


import jax.numpy as jnp
import numpy as np

from public_transportation.assignment.jax_graph_types import JaxGraph


def _dag(*, num_nodes: int, maximum_out_degree: int) -> JaxGraph:
    edges = [
        (tail, tail + step)
        for tail in range(num_nodes)
        for step in range(1, maximum_out_degree + 1)
        if tail + step < num_nodes
    ]
    tail = np.asarray([item[0] for item in edges], dtype=np.int32)
    head = np.asarray([item[1] for item in edges], dtype=np.int32)
    num_links = len(edges)
    out_links = np.zeros((num_nodes, maximum_out_degree), dtype=np.int32)
    out_mask = np.zeros_like(out_links, dtype=bool)
    cursor = np.zeros(num_nodes + 1, dtype=np.int32)
    for node in range(num_nodes):
        indices = np.flatnonzero(tail == node)
        out_links[node, : len(indices)] = indices
        out_mask[node, : len(indices)] = True
        cursor[node + 1] = cursor[node] + len(indices)
    zeros_i = jnp.zeros(num_nodes, dtype=jnp.int32)
    return JaxGraph(
        num_nodes=num_nodes,
        num_links=num_links,
        tail=jnp.asarray(tail),
        head=jnp.asarray(head),
        topo_order=jnp.arange(num_nodes, dtype=jnp.int32),
        topo_order_rev=jnp.arange(num_nodes - 1, -1, -1, dtype=jnp.int32),
        node_time=jnp.arange(num_nodes, dtype=jnp.float32),
        node_stop_index=zeros_i,
        node_time_s=zeros_i,
        node_kind=zeros_i,
        node_trip_index=jnp.full(num_nodes, -1, dtype=jnp.int32),
        out_start=jnp.asarray(cursor),
        out_links_csr=jnp.arange(num_links, dtype=jnp.int32),
        out_links=jnp.asarray(out_links),
        out_mask=jnp.asarray(out_mask),
        link_type=jnp.zeros(num_links, dtype=jnp.int32),
        travel_time=jnp.ones(num_links, dtype=jnp.float32),
        capacity=jnp.full(num_links, jnp.inf, dtype=jnp.float32),
        link_trip_index=jnp.full(num_links, -1, dtype=jnp.int32),
        node_time_bin_index=jnp.full(num_nodes, -1, dtype=jnp.int32),
    )
