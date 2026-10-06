"""
    SupernodeType

A type of supernode partition. The options are

| type                  | name                            |
|:--------------------- |:------------------------------- |
| [`Nodal`](@ref)       | nodal supernode partition       |
| [`Maximal`](@ref)     | maximal supernode partition     |
| [`Fundamental`](@ref) | fundamental supernode partition |
| [`Relaxed`](@ref)     | relaxed supernode partition     |
"""
abstract type SupernodeType end

"""
    Nodal <: SupernodeType

A nodal  supernode partition.
"""
struct Nodal <: SupernodeType end

"""
    Maximal <: SupernodeType

A maximal supernode partition.
"""
struct Maximal <: SupernodeType end

"""
    Fundamental <: SupernodeType

A fundamental supernode partition.
"""
struct Fundamental <: SupernodeType end

"""
    Relaxed{S} <: SupernodeType

    Relaxed(snd::SupernodeType = Fundamental();
        n1 = 4, n2 = 16, n3 = 48, z1 = 0.8, z2 = 0.1, z3 = 0.05)

A relaxed supernode partition. Starting from the base partition `snd`, adjacent
supernodes are amalgamated when the merged front would contain only a bounded
share of explicit zeros, following CHOLMOD's relaxed supernode strategy.

Writing `ns` for the merged column count (residual size), `new` for the number of
explicit zeros that the merge adds, and `z` for the fraction of the merged
supernode's lower-trapezoid entries that are explicit zeros, a merge is accepted
when

    ns ≤ n1  ||  new == 0  ||  (ns ≤ n2 && z < z1)  ||  (ns ≤ n3 && z < z2)  ||  z < z3

The thresholds `n1`–`n3` correspond to CHOLMOD's `nrelax[0..2]` and `z1`–`z3` to its
`zrelax[0..2]`, with the same defaults. The default base is `Fundamental()`, as in
CHOLMOD; `Nodal()` and `Maximal()` are also accepted.

Merge decisions use vertex counts. Vertex weights passed to [`cliquetree`](@ref) or
[`supernodetree`](@ref) only affect the elimination ordering, not these decisions.

!!! note "Deviation from CHOLMOD"
    Explicit zeros added by merges accepted under the `ns ≤ n1` rule are counted
    here. CHOLMOD omits them, so the resulting partition can differ slightly from
    CHOLMOD's.

The result is a clique tree of a chordal supergraph of the filled graph: it has
fewer, larger supernodes, and both [`treefill`](@ref) and [`treewidth`](@ref) can
increase relative to the base partition.

```julia-repl
julia> using CliqueTrees

julia> graph = [
           0 1 0 0 0 0 0 0
           1 0 1 0 0 1 0 0
           0 1 0 1 0 1 1 1
           0 0 1 0 0 0 0 0
           0 0 0 0 0 1 1 0
           0 1 1 0 1 0 0 0
           0 0 1 0 1 0 0 1
           0 0 1 0 0 0 1 0
       ];

julia> label, tree = cliquetree(graph; snd = Relaxed());
```

### References

  - C. Ashcraft and R. Grimes, "The influence of relaxed supernode partitions on
    the multifrontal method", ACM TOMS 15(4), 1989.
  - Y. Chen, T. A. Davis, W. W. Hager and S. Rajamanickam, "Algorithm 887: CHOLMOD,
    supernodal sparse Cholesky factorization and update/downdate", ACM TOMS 35(3),
    2008.
"""
struct Relaxed{S <: SupernodeType} <: SupernodeType
    snd::S
    n1::Int
    n2::Int
    n3::Int
    z1::Float64
    z2::Float64
    z3::Float64
end

function Relaxed(snd::SupernodeType = Fundamental();
        n1 = 4, n2 = 16, n3 = 48, z1 = 0.8, z2 = 0.1, z3 = 0.05)
    snd isa Relaxed && throw(ArgumentError("the base of Relaxed cannot be Relaxed"))
    return Relaxed(snd, n1, n2, n3, z1, z2, z3)
end

# Compact Clique Tree Data Structures in Sparse Matrix Factorizations
# Pothen and Sun
# Figure 4: The Clique Tree Algorithm 2
#
# Compute the maximal supernode partition of the montone transitive extension of an ordered graph.
# The complexity is O(n), where n = |V|.
function stree_impl!(
        new::AbstractVector{V},
        parent::AbstractVector{V},
        ancestor::AbstractVector{V},
        new_in_clique::AbstractVector{V},
        tree::Tree{V},
        colcount::AbstractVector{V},
        snd::Maximal,
    ) where {V}
    @assert length(tree) <= length(new)
    @assert length(tree) <= length(parent)
    @assert length(tree) <= length(ancestor)
    @assert length(tree) <= length(new_in_clique)
    @assert length(tree) <= length(colcount)
    snd = zero(V); n = last(tree)

    for v in tree
        u = zero(V); children = childindices(tree, v)

        for s in children
            if colcount[s] == colcount[v] + one(V)
                u = s
                break
            end
        end

        if ispositive(u)
            new_in_clique[v] = new_in_clique[u]

            for s in children
                if s != u
                    parent[new_in_clique[s]] = new_in_clique[v]
                    ancestor[new_in_clique[s]] = v
                end
            end
        else
            new_in_clique[v] = snd += one(V); new[snd] = v
            parent[snd] = ancestor[snd] = zero(V)

            for s in children
                parent[new_in_clique[s]] = new_in_clique[v]
                ancestor[new_in_clique[s]] = v
            end
        end
    end

    return Parent(snd, parent)
end

# Compute the fundamental supernode partition of the montone transitive extension of an ordered graph.
# The complexity is O(n), where n = |V|.
function stree_impl!(
        new::AbstractVector{V},
        parent::AbstractVector{V},
        ancestor::AbstractVector{V},
        new_in_clique::AbstractVector{V},
        tree::Tree{V},
        colcount::AbstractVector{V},
        snd::Fundamental,
    ) where {V}
    @assert length(tree) <= length(new)
    @assert length(tree) <= length(parent)
    @assert length(tree) <= length(ancestor)
    @assert length(tree) <= length(new_in_clique)
    @assert length(tree) <= length(colcount)
    snd = zero(V); n = last(tree)

    for v in tree
        u = zero(V); children = childindices(tree, v)

        if isone(length(children))
            u = only(children)
        end

        if ispositive(u) && colcount[u] == colcount[v] + one(V)
            new_in_clique[v] = new_in_clique[u]
        else
            new_in_clique[v] = snd += one(V); new[snd] = v
            parent[snd] = ancestor[snd] = zero(V)

            for s in children
                parent[new_in_clique[s]] = new_in_clique[v]
                ancestor[new_in_clique[s]] = v
            end
        end
    end

    return Parent(snd, parent)
end

# Compute the nodal supernode partition of the montone transitive extension of an ordered graph.
# The complexity is O(n), where n = |V|.
function stree_impl!(
        new::AbstractVector{V},
        parent::AbstractVector{V},
        ancestor::AbstractVector{V},
        new_in_clique::AbstractVector{V},
        tree::Tree{V},
        colcount::AbstractVector{V},
        snd::Nodal,
    ) where {V}
    @assert length(tree) <= length(new)
    @assert length(tree) <= length(parent)
    @assert length(tree) <= length(ancestor)
    n = last(tree)

    for i in tree
        j = parentindex(tree, i)

        if isnothing(j)
           j = zero(V)
        end 

        new[i] = i
        parent[i] = j
        ancestor[i] = j
    end

    return Parent(n, parent)
end

# The base partition of a relaxed supernode partition is the wrapped type. The
# amalgamation itself happens in a separate compaction pass (see `relax_impl!`).
function stree_impl!(
        new::AbstractVector{V},
        parent::AbstractVector{V},
        ancestor::AbstractVector{V},
        new_in_clique::AbstractVector{V},
        tree::Tree{V},
        colcount::AbstractVector{V},
        snd::Relaxed,
    ) where {V}
    return stree_impl!(new, parent, ancestor, new_in_clique, tree, colcount, snd.snd)
end

# Postorder the supernode tree. The default makes the base (unkeyed) call and
# ignores the keying workspace; existing outputs are unchanged.
function sndpostorder!_impl!(
        brother::AbstractVector{V},
        child::AbstractVector{V},
        index::AbstractVector{V},
        stack::AbstractVector{V},
        head::AbstractVector{V},
        key::AbstractVector{V},
        tree::Parent{V},
        elmtree::Parent{V},
        new::AbstractVector{V},
        ancestor::AbstractVector{V},
        colcount::AbstractVector{V},
        snd::SupernodeType,
    ) where {V}
    postorder!_impl!(brother, child, index, stack, tree)
    return
end

# For a relaxed partition, postorder by separator size (CHOLMOD's column-count-
# weighted postorder, restricted to supernodes). This numbers each node's
# largest-separator child immediately before it, so it sits next to its parent as
# a merge candidate. The key of supernode j is |S_j| = colcount[new[j]] minus the
# residual size, computed with the same ancestor walk as the residual numbering.
function sndpostorder!_impl!(
        brother::AbstractVector{V},
        child::AbstractVector{V},
        index::AbstractVector{V},
        stack::AbstractVector{V},
        head::AbstractVector{V},
        key::AbstractVector{V},
        tree::Parent{V},
        elmtree::Parent{V},
        new::AbstractVector{V},
        ancestor::AbstractVector{V},
        colcount::AbstractVector{V},
        snd::Relaxed,
    ) where {V}
    @inbounds for j in oneto(last(tree))
        u = new[j]; r = one(V)

        for v in ancestorindices(elmtree, u)
            v == ancestor[j] && break
            r += one(V)
        end

        key[j] = colcount[u] - r
    end

    postorder!_impl!(brother, child, index, stack, head, tree, key)
    return
end

# Decide which adjacent supernodes to amalgamate. `tree` is the postordered
# supernode tree with h = length(tree) nodes; `resptr`/`sepptr` give residual and
# separator sizes. Group state lives at the group's lowest member s: `hi[s]` is
# its top, `ncol[s]` its residual size, `lead[s]` its residual size plus the top
# member's separator size, and `nz[s]` its accumulated explicit zeros. Returns the
# number of groups `k` and the total number of explicit zeros added `total`.
#
# All counting is done in `Int` (resptr/sepptr entries are converted first) so
# that ns² cannot overflow when V is a narrow integer type.
function relax_impl!(
        hi::AbstractVector{V},
        ncol::AbstractVector{Int},
        lead::AbstractVector{Int},
        nz::AbstractVector{Int},
        tree,
        resptr::AbstractVector,
        sepptr::AbstractVector,
        snd::Relaxed,
    ) where {V}
    h = convert(V, length(tree))

    for s in oneto(h)
        r = convert(Int, resptr[s + one(V)] - resptr[s])
        a = convert(Int, sepptr[s + one(V)] - sepptr[s])
        hi[s] = s
        ncol[s] = r
        lead[s] = r + a
        nz[s] = 0
    end

    s = h

    while s > one(V)
        s -= one(V)
        p = parentindex(tree, s)
        #
        # parent(s) must lie in the group [s + 1, hi[s + 1]]
        #
        if !isnothing(p) && !(p > hi[s + one(V)])
            c0 = ncol[s]
            c1 = ncol[s + one(V)]
            ns = c0 + c1
            #
            # new = |R_s| * (|clique(group)| - |S_s|): the explicit zeros the merge
            # adds. lead[s + 1] - c1 is the separator size of the group's top.
            #
            new = c0 * (lead[s + one(V)] - (lead[s] - c0))
            tot = nz[s + one(V)] + new

            if ns <= snd.n1 || iszero(new)
                merge = true
            else
                sz = ns * (ns + 1) / 2 + ns * (lead[s + one(V)] - c1)
                z = tot / sz
                merge = (ns <= snd.n2 && z < snd.z1) || (ns <= snd.n3 && z < snd.z2) || z < snd.z3
            end

            if merge
                hi[s] = hi[s + one(V)]
                nz[s] = tot
                lead[s] = c0 + lead[s + one(V)]
                ncol[s] = ns
            end
        end
    end

    k = zero(V); total = 0; lo = one(V)

    while lo <= h
        k += one(V)
        total += nz[lo]
        lo = hi[lo] + one(V)
    end

    return k, total
end

"""
    DEFAULT_SUPERNODE_TYPE = Maximal()

The default supernode partition.
"""
const DEFAULT_SUPERNODE_TYPE = Maximal()
