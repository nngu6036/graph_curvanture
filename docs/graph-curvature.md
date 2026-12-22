# Graph curvature

**A mathematical reading guide with 72 annotated references**

[Read the illustrated PDF](../output/pdf/graph-curvature.pdf) · [Download the BibTeX bibliography](graph-curvature.bib) · [Jump to the annotated papers](#papers)

How much do two neighborhoods overlap? How fast does heat spread? How do faces fit together? Each question leads to a different definition of curvature.

This guide selects foundational papers, surveys and recent results for undirected graphs, with emphasis on proofs. It covers work found through 21 December 2026. Searches used arXiv, publisher and conference records, and references in the papers. An arXiv year is the first submission year. Recent preprint claims may change.

Unless stated otherwise, graphs are finite, simple, connected and unweighted with at least two vertices. A is adjacency, dᵥ is a vertex degree and d(x,y) counts edges on a shortest path.

## Where to start

For a broad introduction, read Hua and Lin [\[1\]](#ref-1) with Kamtue [\[2\]](#ref-2). For this project, compare [\[14\]](#ref-14) and [\[15\]](#ref-15) before applying results about curvature.

| Topic | Questions | Start with |
| --- | --- | --- |
| [Forman and AF4](#section-2) | Derive the edge formula, test overlapping cycles and see what a sorted profile loses. | [\[9\]](#ref-9) [\[14\]](#ref-14) [\[15\]](#ref-15) [\[16\]](#ref-16) |
| [Random walks](#section-5) | Couple two walks, calculate idleness and prove bounds on diameter and eigenvalues. | [\[18\]](#ref-18) [\[19\]](#ref-19) [\[22\]](#ref-22) [\[23\]](#ref-23) |
| [Heat and entropy](#section-7) | Use the graph Laplacian, its local quadratic forms and entropy along transport paths. | [\[27\]](#ref-27) [\[31\]](#ref-31) [\[33\]](#ref-33) [\[34\]](#ref-34) |
| [Topology and distance](#section-9) | Compare angle deficits, hyperbolicity, effective resistance and distance matrices. | [\[4\]](#ref-4) [\[7\]](#ref-7) [\[41\]](#ref-41) [\[42\]](#ref-42) |
| [Examples and uses](#section-11) | Compare scores, test profile matching and read the corrected Ricci-flat classification. | [\[13\]](#ref-13) [\[59\]](#ref-59) [\[66\]](#ref-66) [\[71\]](#ref-71) |

The [AF4 implementation](../src/af4_flow/curvature.py) and [source construction](../src/af4_flow/sources.py) motivate sections 3, 4 and 12. The counting identities, examples and loss interpretation below are direct calculations.

<a id="section-2"></a>

## 2. Forman curvature from the Laplacian

Which edges compete with an edge for the same endpoints or faces? Forman’s construction turns this incidence question into a curvature term in the Laplacian on edge functions. [\[9\]](#ref-9) [\[10\]](#ref-10)

### Start with an oriented boundary matrix

Choose an arbitrary direction for each edge. Let B₁ have one column per edge, with −1 at the tail and +1 at the head. Attach disks to selected simple cycles. Each column of B₂ records the signed boundary of one disk. Unit cell weights give the edge Hodge Laplacian H and the following curvature. [\[9\]](#ref-9) [\[13\]](#ref-13) [\[15\]](#ref-15)

$$
H=B_1^{\mathsf{T}}B_1+B_2B_2^{\mathsf{T}},\qquad F_X(e)=H_{ee}-\sum_{f\ne e}|H_{ef}|.
$$

Changing an edge orientation reverses signs in its row and column. The diagonal and absolute values stay fixed. For a graph with no disks, each diagonal entry is 2. An edge uv has dᵤ + dᵥ − 2 other incident edges, each with absolute entry 1. This gives the ordinary Forman formula.

$$
F(uv)=2-[(d_u-1)+(d_v-1)]=4-d_u-d_v.
$$

### Why a triangle adds three

Filling one triangle increases the diagonal by 1. At each endpoint, one signed face term cancels an incident entry, adding 2 more to the curvature. Distinct triangles through uv use different adjacent edges. If all triangles and only triangles are filled, the formula is exact for every simple graph. [\[11\]](#ref-11) [\[14\]](#ref-14) [\[15\]](#ref-15)

$$
F_{\triangle}(uv)=4-d_u-d_v+3T_{uv}.
$$

### Why a square can add two

An isolated r-sided face contributes 1 on the diagonal, cancels two adjacent entries and creates r − 3 nonadjacent entries of absolute value 1. The net change is 1 + 2 − (r − 3) = 6 − r. These increments add when distinct selected cycles through e have no other common edge. [\[12\]](#ref-12) [\[15\]](#ref-15)

> When two faces share more edges, their signed contributions enter the same matrix entry before the absolute value is taken. The short-cycle count alone can then give a different answer.

<a id="section-3"></a>

## 3. Two formulas called AF4

The repository uses the coefficients in Fesser and Weber, equation (2), and specifies how to count squares. The incidence definition in Fesser et al. uses the full edge Laplacian. [\[14\]](#ref-14) [\[15\]](#ref-15)

### Count walks, then remove backtracking

For an edge uv of a simple, unweighted graph with adjacency matrix A, define T as the number of triangles through that edge and Q as the number of simple four-cycles through it. A cycle with a diagonal still counts. Each cycle is counted once per edge, regardless of orientation.

$$
T_{uv}=(A^2)_{uv},\qquad Q_{uv}=(A^3)_{uv}-d_u-d_v+1.
$$

A length-three walk u,a,b,v fails to use four distinct vertices exactly when a = v or b = u. These cases give dᵥ and dᵤ walks. Both include u,v,u,v. Subtract the two counts and add their intersection back once. Each remaining walk closes with vu to form one square.

$$
S(uv)=4-d_u-d_v+3T_{uv}+2Q_{uv}.
$$

### Work one edge of the complete graph on four vertices

Fix the edge $uv$ and call the other vertices $a,b$. Its two four-cycles are $u,v,a,b,u$ and $u,v,b,a,u$.

Each endpoint has degree 3. Both other vertices close a triangle and either ordering of those two vertices closes a square. Thus F = −2, the triangle score is 4 and the additive score S = 8. Requiring induced squares would give 4 instead.

For the cellular version, fill every triangle and every simple square. The diagonal is 2 + 4 = 6. Each of the four adjacent edges shares a triangle and a square with uv, leaving absolute entry 1. The two squares traverse the opposite edge in opposite directions, so that entry cancels.

$$
F_X(uv)=6-4=2,\qquad S(uv)=-2+3(2)+2(2)=8.
$$

> Cite [14, Eq. 2](#ref-14) for the coefficients. State that all simple four-cycles, including chorded ones, count. Cite [\[15\]](#ref-15) when discussing why the cellular definition can differ.

<a id="section-4"></a>

## 4. What a curvature profile preserves

Sorting the edge scores discards which edge received which value. Two identities make the remaining information precise. Both follow directly from the additive definition in [section 3](#section-3).

### A sum identity for degree-preserving rewiring

Write m for the number of edges and C₃ and C₄ for the numbers of unoriented simple cycles of lengths three and four. Each vertex contributes its degree once per incident edge. Every triangle appears on three edges and every square on four.

$$
\sum_{e\in E} S(e)=4m-\sum_{v\in V}d_v^2+9C_3+8C_4.
$$

At fixed degrees, changing the mean score measures a specific combination of triangle and square counts. Even ordinary Forman values can change under a degree-preserving switch, since the pairing of endpoint degrees can change. Their sum stays fixed.

### The sorted loss is one-dimensional transport

Let a and b be sorted lists of m edge scores, each carrying mass 1/m at every entry. Their mean squared error equals the squared 2-Wasserstein distance on the real line between the two empirical measures.

$$
W_2^2(\mu_a,\mu_b)=\frac{1}{m}\sum_{i=1}^{m}(a_i-b_i)^2.
$$

To prove it, uncross any pair a ≤ a′ matched to b′ ≥ b in reverse order. The cost drops by 2(a′ − a)(b′ − b) ≥ 0. Splitting off equal amounts of crossed mass yields the same argument for fractional plans.

### A zero-loss pair with different diameters

Join three disjoint paths at a single hub. Take arm lengths 3, 3, 3 for one tree and 2, 2, 5 for the other. A longest path follows the two longest arms, giving diameters 6 and 7 respectively.

Both trees have one hub of degree 3, six vertices of degree 2 and three leaves. With no cycles, each sorted profile has three copies each of −1, 0 and 1. Their diameters differ, so there is no isomorphism.

> A curvature match can guide construction while leaving shortest paths undetermined. Roost et al. [\[16\]](#ref-16) address prescribed profiles. Their exact reconstruction argument concerns ordinary Forman curvature.

<a id="section-5"></a>

## 5. Ollivier curvature as contraction

Start two random walks one edge apart. If their next-step distributions can be coupled at an average distance below one, that edge has positive Ollivier curvature. [\[17\]](#ref-17) [\[18\]](#ref-18)

### Specify the walk as well as the graph

Let d be hop distance and p the probability of staying put. The remaining mass moves uniformly to neighbors. A coupling π is a nonnegative table with row sums μ and column sums ν. Its entry π(a,b) is the mass moved from a to b.

$$
\mu_x^p=p\delta_x+\frac{1-p}{d_x}\sum_{z\sim x}\delta_z,\qquad W_1(\mu,\nu)=\min_{\pi\in\Pi(\mu,\nu)}\sum_{a,b}d(a,b)\pi(a,b).
$$

$$
\kappa_p(x,y)=1-\frac{W_1(\mu_x^p,\mu_y^p)}{d(x,y)}\qquad(x\ne y).
$$

For an upper bound on cost, exhibit a coupling. For a matching lower bound, find a 1-Lipschitz function f. The dual formula holds because finite optimal transport is a linear program. [\[18\]](#ref-18) [\[20\]](#ref-20) [\[21\]](#ref-21)

$$
W_1(\mu,\nu)=\max_{\mathrm{Lip}(f)\leq 1}\sum_z f(z)\,[\mu(z)-\nu(z)].
$$

### Example on a triangle

Take p = 0 and adjacent vertices x,y with common neighbor z. Keep half the mass at z and move half from y to x. This costs 1/2. The function measuring distance to x has expectation difference 1/2, proving optimality. Hence $\kappa_0$ = 1/2.

### Example on a tree

For any tree edge xy, the off-edge branches require costs 1 − 1/dₓ and 1 − 1/dᵧ at p = 0. The central edge must carry the absolute mass imbalance between its two sides. These costs add because every pair has a unique path and opposing flows can cancel.

$$
W_1=s+|s-1|,\qquad s=2-\frac{1}{d_x}-\frac{1}{d_y},\qquad \kappa_0=-2\max(0,s-1).
$$

> At two degree-three endpoints, $\kappa_0$ = −2/3. Each step puts mass farther into separate branches. A triangle allows half the mass to stay exactly where it is. [\[20\]](#ref-20) [\[40\]](#ref-40)

<a id="section-6"></a>

## 6. From an edge to the whole graph

Lin, Lu and Yau isolate what happens when very little mass moves. This removes the arbitrary choice of a fixed idleness while keeping the choice of random walk explicit. [\[19\]](#ref-19) [\[22\]](#ref-22) [\[23\]](#ref-23)

### Differentiate at the fully idle step

When p = 1, every walker stays at its start, so $\kappa_1$ = 0. The informative quantity is the rate as the moving mass tends to zero.

$$
\kappa_{\mathrm{LLY}}(x,y)=\lim_{p\uparrow 1}\frac{\kappa_p(x,y)}{1-p}.
$$

For adjacent vertices, the idleness function is concave with at most three linear pieces. The last linear interval starts no later than 1/(1 + max(dₓ,dᵧ)). Thus the LLY curvature equals 2$\kappa_{1/2}$ for the simple walk in this guide. This is exact even if earlier slopes differ. [22, Thm. 1.1](#ref-22)

### Proof of the diameter bound

Assume every edge has LLY curvature ≥ K > 0. For p sufficiently close to 1, the edge transport cost is at most 1 − (1 − p)K. Sum along a shortest path using the triangle inequality for W₁. Moving each endpoint to its own one-step law costs exactly 1 − p. Hence for D = d(x,y),

$$
D\leq 2(1-p)+[1-(1-p)K]D\quad\Longrightarrow\quad D\leq 2/K.
$$

### Proof of a spectral gap

On a finite connected graph let P be the simple random-walk matrix. Apply the dual formula in [section 5](#section-5) to any function f and the lazy walk P(p) = pI + (1 − p)P. The edge bound gives

$$
\mathrm{Lip}(P(p) f)\leq[1-(1-p)K]\,\mathrm{Lip}(f).
$$

If (I − P)f = λf for a nonconstant eigenfunction, P(p) multiplies it by 1 − (1 − p)λ, positive near p = 1. Cancel its nonzero Lipschitz constant to obtain λ ≥ K. This bounds the first positive eigenvalue of the normalized Laplacian. [\[19\]](#ref-19) [\[24\]](#ref-24)

> These arguments use a lower bound on every edge. A positive average or a high AF4 score does not supply the hypothesis. For equality and growth questions see [\[49\]](#ref-49) [\[50\]](#ref-50) [\[53\]](#ref-53) [\[54\]](#ref-54).

<a id="section-7"></a>

## 7. Bakry-Émery curvature at a vertex

Instead of moving two point masses, test how every function changes under heat flow. The resulting lower bound is local to a vertex, with a dimension parameter N. [\[25\]](#ref-25) [\[26\]](#ref-26) [\[27\]](#ref-27)

### Two quadratic forms

Use the Markov generator Lf(x) = Σᵧ q(x,y)(f(y) − f(x)) with nonnegative rates on edges. The unnormalized choice gives each neighbor rate 1. The normalized choice gives rate 1/dₓ. Write Γ(f) for Γ(f,f).

$$
\Gamma(f,g)=\frac{1}{2}\left[L(fg)-fLg-gLf\right],\qquad \Gamma_2(f)=\frac{1}{2}L\Gamma(f)-\Gamma(f,Lf).
$$

Expanding Γ(f)(x) gives half the weighted sum of squared differences across incident edges. The iterated form Γ₂ measures how heat acts on this energy. The curvature-dimension condition CD(K,N), for N > 0, asks that every function satisfy

$$
\Gamma_2(f)(x)\geq K\Gamma(f)(x)+\frac{(Lf(x))^2}{N}.
$$

For N = ∞ the last term vanishes. The largest valid K is the curvature at x. Scaling L by c > 0 scales Γ by c and Γ₂ by c², hence K by c. The choice of Laplacian affects the result. [\[29\]](#ref-29)

### Why this becomes a small matrix problem

Subtract f(x) so it is zero. Γ₂ uses values only within two hops. Fix the values on the first sphere, then minimize the quadratic form over the second sphere. A Schur complement performs this elimination. The smallest generalized eigenvalue relative to Γ gives the sharp K. [\[31\]](#ref-31)

### Proof of the eigenvalue bound

On a finite reversible chain, average over its stationary law π. The mean of LΓ(f) vanishes, and integration by parts gives Eπ Γ₂(f) = Eπ (Lf)². For −Lf = λf with λ > 0, also Eπ Γ(f) = λ Eπ f². A uniform CD(K,N) with N > 1 yields

$$
\lambda^2\geq K\lambda+\lambda^2/N,\qquad \lambda\geq\frac{N}{N-1}K.
$$

> For N = ∞ this reduces to λ ≥ K. For heat kernel estimates, the failure of the diffusion chain rule on graphs motivates modified conditions such as CDE in [\[28\]](#ref-28).

<a id="section-8"></a>

## 8. Entropy along transport paths

Erbar and Maas place curvature on the space of probability densities of a finite reversible chain. Their distance is designed so that heat is the gradient flow of entropy. [\[33\]](#ref-33) [\[34\]](#ref-34) [\[35\]](#ref-35)

### The logarithmic mean connects heat to entropy

Let q be jump rates, π the stationary probability and ρ a positive density with Σₓ π(x)ρ(x) = 1. Reversibility means π(x)q(x,y) = π(y)q(y,x). Define the relative entropy and the logarithmic mean, using θ(a,a) = a.

$$
\mathcal{H}(\rho)=\sum_x\pi(x)\rho(x)\log\rho(x),\qquad \theta(a,b)=\frac{a-b}{\log a-\log b}.
$$

The identity θ(a,b)(log a − log b) = a − b is the essential step. A difference of entropy derivatives becomes an ordinary density difference when weighted by this mean.

### Build the metric from a continuity equation

For a path of densities and potentials write θₓᵧ = θ(ρ(x),ρ(y)) and Δψₓᵧ = ψ(y) − ψ(x). Among paths joining the endpoints and satisfying the first equation, minimize the integrated energy in the second.

$$
\dot{\rho}(x)+\sum_y q(x,y)\theta_{xy}\Delta\psi_{xy}=0.
$$

$$
\mathcal{W}^2(\rho_0,\rho_1)=\inf_{\rho,\psi}\int_0^1\frac{1}{2}\sum_{x,y}\pi(x)q(x,y)\theta_{xy}(\Delta\psi_{xy})^2\,dt.
$$

Set ψ = −log ρ. The identity above gives the heat equation directly, with time derivative Lρ. The state-dependent weight distinguishes this metric from simply moving mass along shortest paths.

### What lower curvature means

An entropic Ricci bound K requires the following inequality along every constant-speed geodesic between densities, using the continuous extension to the boundary. [\[34\]](#ref-34) [\[36\]](#ref-36)

$$
\mathcal{H}(\rho_t)\leq(1-t)\mathcal{H}(\rho_0)+t\mathcal{H}(\rho_1)-\frac{K}{2}t(1-t)\mathcal{W}^2(\rho_0,\rho_1).
$$

> Positive K gives functional inequalities controlling relaxation to equilibrium. Comparison with other curvatures needs hypotheses. See [\[38\]](#ref-38) for separating examples and [\[39\]](#ref-39) for a stronger common sufficient condition.

<a id="section-9"></a>

## 9. Angles, topology and thin triangles

A graph can carry several different surfaces. Choose its faces before measuring angle deficit. The shortest-path metric alone supports a separate, global question about thin triangles. [\[1\]](#ref-1) [\[2\]](#ref-2) [\[8\]](#ref-8)

### Curvature from a face decomposition

Suppose a graph tiles a closed surface by polygons, with two faces per edge and disk neighborhoods at vertices. Use regular Euclidean polygons of unit side length. If a face f has r sides, its corner angle in full turns is 1/2 − 1/r. Subtract all incident corners from one full turn. [\[4\]](#ref-4) [\[5\]](#ref-5) [\[6\]](#ref-6)

$$
K(v)=1-\frac{d_v}{2}+\sum_{f\ni v}\frac{1}{|f|}.
$$

### A one-line Gauss-Bonnet proof

Vertex degrees sum to twice the edge count. Every r-sided face contributes 1/r at each of its r corners, hence 1 overall. Summing gives the Euler characteristic of the surface X.

$$
\sum_v K(v)=|V|-|E|+|F|=\chi(X).
$$

On a triangulated surface the formula becomes 1 − dᵥ/6. Each of the twelve degree-five vertices of an icosahedron contributes 1/6, giving 2 for a sphere. Degree six is flat and degree seven has negative defect.

### The same graph can have a different Euler characteristic

The four triangular faces of a tetrahedron give 2 for the boundary sphere. The clique complex of its graph also fills the three-dimensional simplex, giving 4 − 6 + 4 − 1 = 1. For the clique complex, distribute each clique’s alternating contribution equally among its vertices. [\[7\]](#ref-7)

$$
K_{\mathrm{cl}}(v)=\sum_{k\geq1}\frac{(-1)^{k-1}}{k}\,\#\{k\mathrm{-cliques\ containing\ }v\}.
$$

### Gromov hyperbolicity uses only distances

For any four vertices, form the three sums of distances obtained by pairing them. If the two largest sums differ by at most 2δ for every quadruple, the graph is δ-hyperbolic in the four-point convention. Tree metrics have δ = 0. [\[8\]](#ref-8)

> A branching tree can be 0-hyperbolic and have negative Ollivier curvature on its interior edges. The two numbers test different geometric properties.

<a id="section-10"></a>

## 10. Curvature from resistance and distance

An edge can belong to a long detour invisible to triangles and squares. Effective resistance sees every conducting path through the network. [\[41\]](#ref-41) [\[43\]](#ref-43)

### From an electrical network to a vertex sum

Give edge xy conductance cₓᵧ > 0. Write L for the positive weighted combinatorial Laplacian here, L⁺ for its pseudoinverse and bₓᵧ for the difference of coordinate vectors. Devriendt and Lambiotte define vertex curvature p and link curvature as follows. [\[41\]](#ref-41)

$$
R_{xy}=b_{xy}^{\mathsf{T}}L^+b_{xy},\qquad p_x=1-\frac{1}{2}\sum_{y\sim x}c_{xy}R_{xy},\qquad \kappa_R(x,y)=\frac{2(p_x+p_y)}{R_{xy}}.
$$

### Why the vertex curvatures sum to one

For a connected graph on n vertices, the image of L has dimension n − 1. Expand L as a sum of rank-one edge matrices and take a trace. This is Foster’s identity in the present notation.

$$
\sum_{xy\in E}c_{xy}R_{xy}=\mathrm{tr}(L^+L)=n-1,\qquad \sum_x p_x=n-(n-1)=1.
$$

In an unweighted tree every edge has resistance 1, so pₓ = 1 − dₓ/2. The link value is exactly 4 − dₓ − dᵧ. On an n-cycle the edge resistance is (n − 1)/n because a single edge runs in parallel with the other n − 1 edges.

$$
p_x=1/n,\qquad \kappa_R=4/(n-1).
$$

Every cycle with n ≥ 5 has additive AF4 equal to zero. Resistance still distinguishes their lengths. The difference reflects the long alternate path.

### Another route through a linear system

Steinerberger uses the shortest-path distance matrix D. Seek a vector w that makes the total weighted distance from every vertex the same. [\[42\]](#ref-42)

$$
Dw=n\mathbf{1}.
$$

> When D is singular, the system can have multiple solutions or none. State the convention used in those cases. A related definition in [\[43\]](#ref-43) replaces the shortest-path matrix with resistance distances.

<a id="section-11"></a>

## 11. Seven curvatures on the same edge

A square and a pentagon both have zero ordinary Forman curvature. Lazy transport distinguishes them, as does effective resistance. A complete graph shows how even the two AF4 conventions separate.

| Graph | F | AF3 | S (AF4) | Cellular | $\kappa_0$ | LLY | Resistance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Triangle C₃ | 0 | 3 | 3 | 3 | 1/2 | 3/2 | 2 |
| Square C₄ | 0 | 0 | 2 | 2 | 0 | 1 | 4/3 |
| Pentagon C₅ | 0 | 0 | 0 | 0 | 0 | 1/2 | 1 |
| Hexagon C₆ | 0 | 0 | 0 | 0 | 0 | 0 | 4/5 |
| Complete K₄ | −2 | 4 | 8 | 2 | 2/3 | 4/3 | 2 |
| Bipartite K₃,₃ | −2 | −2 | 6 | −2 | 0 | 2/3 | 6/5 |
| Tree edge (3,3) | −2 | −2 | −2 | −2 | −2/3 | −2/3 | −2 |

All rows use a representative edge in a simple unweighted graph. F is ordinary Forman. S counts all simple four-cycles. The cellular column fills every triangle and square with a unit-weight face. AF3 fills only triangles. The two walk columns use the normalized simple walk and the resistance column uses unit conductances. These examples follow from the definitions. [\[9\]](#ref-9) [\[14\]](#ref-14) [\[15\]](#ref-15) [\[18\]](#ref-18) [\[19\]](#ref-19) [\[41\]](#ref-41)

### Check the five-cycle by hand

At idleness 1/2, cancel common mass at the two endpoints. Move a quarter between the endpoints and a quarter between their two outer neighbors at distance two. This costs 3/4. A potential with successive values 1, 0, −1, 0, 1 around the cycle, starting at the first endpoint, certifies that cost. Thus $\kappa_{1/2}$ = 1/4 and LLY curvature = 1/2.

### Why maximizing over faces is a different operation

Jost and Münch identify the infinitesimal Ollivier curvature for a fixed weighted graph with the maximum cellular Forman curvature on an edge, varying the admissible weighted two-cells while keeping the one-skeleton fixed. The optimization is edge by edge. [13, Thm. 1.2](#ref-13)

$$
\kappa_L(e)=\max_{X:\,X^{(1)}=G}F_X(e).
$$

> Match the vertex and edge weights on both sides. With unit weights on a d-regular graph the generator runs d times faster than the normalized walk. On K₄ the optimized value is 3 × 4/3 = 4. Filling just the triangles attains it, while filling all squares as well gives 2.

<a id="section-12"></a>

## 12. What the results imply for generation

The project predicts a sorted AF4 profile from the degrees, builds a degree-compatible source and uses distance-based alignment during training. Three distinctions matter for interpreting this pipeline.

### Degrees leave the target uncertain

The triangular prism and the complete bipartite graph K₃,₃ each have six vertices of degree three. In the prism, six triangle edges have T = 1 and Q = 1. Its three remaining edges have T = 0 and Q = 2. Every edge of K₃,₃ has T = 0 and Q = 4.

$$
S_{\mathrm{prism}}=(2,2,2,3,3,3,3,3,3),\qquad S_{K_{3,3}}=(6,6,6,6,6,6,6,6,6).
$$

With squared loss, a degree-only predictor targets the conditional mean profile. For an equal mixture of these two graphs, the last six coordinates would be 4.5, impossible for any integer AF4 profile. Report the prediction error separately from the cost of realizing that prediction. [\[16\]](#ref-16) [\[64\]](#ref-64)

### Curvature flow and flow matching solve different equations

In curvature flow, an edge metric or transition kernel evolves by a rule involving its current curvature. The following length equation illustrates one common type of normalization. Here the bar denotes a length-weighted mean over edges. [\[44\]](#ref-44) [\[45\]](#ref-45) [\[46\]](#ref-46) [\[47\]](#ref-47) [\[48\]](#ref-48) [\[56\]](#ref-56)

$$
\dot{\ell}_e=(\overline{\kappa}-\kappa_e)\ell_e,\qquad \overline{\kappa}=\frac{\sum_e\ell_e\kappa_e}{\sum_e\ell_e}.
$$

The repository learns a velocity on adjacency matrices. Curvature guides endpoint selection and alignment. Existence, convergence and preservation results for particular curvature flows need separate proofs for that learned trajectory.

### A controlled comparison

Hold the degree sequence, connectivity rule and search budget fixed. Compare degree-only construction, triangle augmentation and additive AF4. Record triangle counts, square counts, distances and profile error separately. A filtration can also retain where high and low scores occur. [\[59\]](#ref-59)

> Balanced Forman curvature [\[57\]](#ref-57) [\[63\]](#ref-63) has its own normalization and treatment of square participation. Results about graph neural network bottlenecks [\[58\]](#ref-58) [\[61\]](#ref-61) [\[62\]](#ref-62) do not imply better generation quality.

<a id="section-13"></a>

## 13. Which graphs are Ricci-flat?

The Petersen graph has zero Lin-Lu-Yau curvature on every edge. Its non-lazy Ollivier curvature is negative and its additive AF4 is −2. An assignment argument explains all three answers.

### Transport on regular graphs is an assignment

Let x,y be adjacent vertices of degree d. Use idleness p = 1/(d + 1). Each walk is uniform on its closed neighborhood. Common mass can stay in place by the triangle inequality. Let X and Y be the two remaining sets after removing the intersection from each closed neighborhood.

An optimum can be chosen as a bijection. Multiply the remaining coupling by (d + 1) to get a doubly stochastic matrix. It is a convex combination of permutation matrices, so one of them costs no more than the average. Write M for the minimum total distance of a bijection, with M = 0 for empty sets. The final linear interval in [section 6](#section-6) gives the curvature formula. [\[22\]](#ref-22) [\[71\]](#ref-71)

$$
M=\min_{\sigma:X\to Y\ \mathrm{bijective}}\quad\sum_{a\in X}d(a,\sigma(a)),\qquad \kappa_{\mathrm{LLY}}(x,y)=\frac{d+1-M}{d}.
$$

### Compute the Petersen graph

The Petersen graph is cubic, has diameter two and has no triangles or squares. After the endpoints cancel, there are two vertices on each side. Every cross distance is two, since an adjacent pair would complete a square. Hence M = 4 and LLY curvature = 0. With no triangles or squares, S = 4 − 3 − 3 = −2.

At zero idleness, match y to one neighbor of y other than x, and a neighbor of x to x. The last pair costs two. At least one such pair must remain, so the optimal total is 1 + 1 + 2. Dividing by three gives W₁ = 4/3 and $\kappa_0$ = −1/3. [\[68\]](#ref-68) [\[71\]](#ref-71) [\[72\]](#ref-72)

### Read the classification with its erratum

For connected simple graphs of girth at least five, the corrected list of Lin-Lu-Yau flat graphs consists of the two-way infinite path, cycles of length at least six, and the dodecahedral, Petersen, half-dodecahedral and Triplex graphs. The girth is the shortest cycle length, taken as infinite on a tree. [\[65\]](#ref-65) [\[66\]](#ref-66)

> The original proof implicitly assumed that every cubic example admitted a surface embedding with pentagonal faces. The erratum adds the Triplex. The cubic subcase has a separate proof in [\[67\]](#ref-67). For maximum degree conditions see [\[69\]](#ref-69) [\[70\]](#ref-70).

<a id="papers"></a>

## Annotated papers

Titles link to the publisher or the cited arXiv version. A second link indicates an available manuscript or full text. The final code on each entry is its BibTeX key.

### Surveys, faces and metric geometry

<a id="ref-1"></a>

**1. [Curvature notions on graphs](https://doi.org/10.1007/s11464-016-0578-z)**  
Bobo Hua, Yong Lin (2016). *Frontiers of Mathematics in China 11, 1275-1290* · `HuaLin2016`  
Start here for the link between face angles on planar graphs and analytic curvature bounds on general graphs.

<a id="ref-2"></a>

**2. [Combinatorial, Bakry-Émery, Ollivier's Ricci curvature notions and their motivation from Riemannian geometry](https://arxiv.org/abs/1803.08898)**  
Supanat Kamtue (2018). *arXiv 1803.08898* · `Kamtue2018`  
Read alongside Hua and Lin for the Riemannian motivation behind diameter and eigenvalue bounds.

<a id="ref-3"></a>

**3. [A roadmap for curvature-based geometric data analysis and learning](https://arxiv.org/abs/2510.22599)**  
Yasharth Yadav, Kelin Xia (2025). *arXiv 2510.22599* · `YadavXia2025`  
A broader review of discrete models for graphs, complexes and point clouds. Use its taxonomy to find adjacent work.

<a id="ref-4"></a>

**4. [Combinatorial curvature for planar graphs](https://doi.org/10.1002/jgt.10004)**  
Yusuke Higuchi (2001). *Journal of Graph Theory 38, 220-229* · `Higuchi2001`  
Develops vertex curvature for planar graphs from face sizes and asks what strict positivity forces.

<a id="ref-5"></a>

**5. [An analogue of the Descartes-Euler formula for infinite graphs and Higuchi's conjecture](https://doi.org/10.1090/S0002-9947-07-04125-6)**  
Matt DeVos, Bojan Mohar (2007). *Transactions of the American Mathematical Society 359, 3287-3300* · [PDF](https://www.sfu.ca/~mohar/Reprints/2007/BM07_TAMS359_DeVos_DescartesEulerforInfiniteGraphs.pdf) · `DeVosMohar2007`  
Proves the finiteness conjecture for positively curved tessellations under the paper’s incidence hypotheses.

<a id="ref-6"></a>

**6. [Curvature, geometry and spectral properties of planar graphs](https://doi.org/10.1007/s00454-011-9333-0)**  
Matthias Keller (2011). *Discrete & Computational Geometry 46, 500-525* · [arXiv](https://arxiv.org/abs/1101.2970) · `Keller2011`  
Tracks nonpositive curvature through distance spheres and cut loci on planar graphs.

<a id="ref-7"></a>

**7. [A graph theoretical Gauss-Bonnet-Chern Theorem](https://arxiv.org/abs/1111.5395)**  
Oliver Knill (2011). *arXiv 1111.5395* · `Knill2011`  
Distributes the Euler characteristic of the clique complex over vertices by counting cliques in unit spheres.

<a id="ref-8"></a>

**8. [Hyperbolic Groups](https://doi.org/10.1007/978-1-4613-9586-7_3)**  
Mikhael Gromov (1987). *Essays in Group Theory 8, 75-263* · `Gromov1987`  
Foundational source on hyperbolic metric spaces. Thin triangles concern the whole path metric.

### Forman curvature and short cycles

<a id="ref-9"></a>

**9. [Bochner's method for cell complexes and combinatorial Ricci curvature](https://doi.org/10.1007/s00454-002-0743-x)**  
Robin Forman (2003). *Discrete & Computational Geometry 29, 323-374* · [PDF](https://link.springer.com/content/pdf/10.1007/s00454-002-0743-x.pdf) · `Forman2003`  
The original cellular Bochner decomposition. Read the one-cell case before choosing any graph augmentation.

<a id="ref-10"></a>

**10. [Forman curvature for complex networks](https://doi.org/10.1088/1742-5468/2016/06/063206)**  
R. P. Sreejith, Karthikeyan Mohanraj, Jürgen Jost, Emil Saucan, Areejit Samal (2016). *Journal of Statistical Mechanics: Theory and Experiment 2016, 063206* · [arXiv](https://arxiv.org/abs/1603.00386) · `SreejithEtAl2016`  
Adapts Forman curvature to weighted and unweighted networks. Unit weights give the degree formula.

<a id="ref-11"></a>

**11. [Comparative analysis of two discretizations of Ricci curvature for complex networks](https://doi.org/10.1038/s41598-018-27001-3)**  
Areejit Samal, R. P. Sreejith, Jiao Gu, Shiping Liu, Emil Saucan, Jürgen Jost (2018). *Scientific Reports 8, 8650* · [arXiv](https://arxiv.org/abs/1712.07600) · `SamalEtAl2018`  
Introduces triangle information into the comparison with transport. Empirical correlation depends on the graph family.

<a id="ref-12"></a>

**12. [Enhanced Forman curvature and its relation to Ollivier curvature](https://doi.org/10.1209/0295-5075/133/60006)**  
Philip Tee, C. A. Trugenberger (2021). *EPL 133, 60006* · [arXiv](https://arxiv.org/abs/2102.12329) · `TeeTrugenberger2021`  
Derives short-cycle corrections under restrictions on shared edges. Check these assumptions before applying the formula.

<a id="ref-13"></a>

**13. [Characterizations of Forman curvature](https://arxiv.org/abs/2110.04554)**  
Jürgen Jost, Florentin Münch (2021). *arXiv 2110.04554* · `JostMunch2021`  
Theorem 1.2 and Corollary 6.1 optimize cell weights for each edge. The resulting curvature has a transport dual.

<a id="ref-14"></a>

**14. [Mitigating Over-Smoothing and Over-Squashing Using Augmentations of Forman-Ricci Curvature](https://proceedings.mlr.press/v231/fesser24a.html)**  
Lukas Fesser, Melanie Weber (2024). *Proceedings of the Second Learning on Graphs Conference 231, 19:1-19:28* · [PDF](https://proceedings.mlr.press/v231/fesser24a/fesser24a.pdf) · `FesserWeber2024`  
Section 2.2, equations (1) and (2), gives the additive triangle and quadrangle scores. Specify your counting rule separately.

<a id="ref-15"></a>

**15. [Augmentations of Forman's Ricci Curvature and their Applications in Community Detection](https://doi.org/10.1088/2632-072X/ad64a3)**  
Lukas Fesser, Sergio Serrano de Haro Iváñez, Karel Devriendt, Melanie Weber, Renaud Lambiotte (2024). *Journal of Physics: Complexity 5, 035010* · [arXiv](https://arxiv.org/abs/2306.06474) · `FesserEtAl2024`  
Equations (2) and (4) in the arXiv text use signed cycle incidences. The discussion explains why overlap matters.

<a id="ref-16"></a>

**16. [Exploring the space of graphs with fixed discrete curvatures](https://doi.org/10.1088/2632-072X/ad679f)**  
Michelle Roost, Karel Devriendt, Giulio Zucal, Jürgen Jost (2024). *Journal of Physics: Complexity 5, 035011* · [arXiv](https://arxiv.org/abs/2402.18203) · `RoostEtAl2024`  
Distinguishes approximate search for general curvature profiles from exact reconstruction for degree-based Forman curvature.

### Random walks and optimal transport

<a id="ref-17"></a>

**17. [Ricci curvature of metric spaces](https://doi.org/10.1016/j.crma.2007.10.041)**  
Yann Ollivier (2007). *Comptes Rendus Mathématique 345, 643-646* · `Ollivier2007`  
A short entry point to coarse Ricci curvature as a local contraction coefficient for a random walk.

<a id="ref-18"></a>

**18. [Ricci curvature of Markov chains on metric spaces](https://doi.org/10.1016/j.jfa.2008.11.001)**  
Yann Ollivier (2009). *Journal of Functional Analysis 256, 810-864* · [arXiv](https://arxiv.org/abs/math/0701886) · `Ollivier2009`  
The general metric-space theory. Start with couplings and Lipschitz contraction, then read the spectral results.

<a id="ref-19"></a>

**19. [Ricci curvature of graphs](https://doi.org/10.2748/tmj/1325886283)**  
Yong Lin, Linyuan Lu, Shing-Tung Yau (2011). *Tohoku Mathematical Journal 63, 605-627* · [PDF](https://people.math.sc.edu/lu/papers/graphcurv.pdf) · `LinLuYau2011`  
Defines the high-idleness derivative on graphs and proves diameter and normalized spectral bounds.

<a id="ref-20"></a>

**20. [Ollivier's Ricci curvature, local clustering and curvature dimension inequalities on graphs](https://doi.org/10.1007/s00454-013-9558-1)**  
Jürgen Jost, Shiping Liu (2014). *Discrete & Computational Geometry 51, 300-322* · [arXiv](https://arxiv.org/abs/1103.4037) · `JostLiu2014`  
Bounds transport using common neighbors and endpoint degrees. Trees show precisely how branching enters.

<a id="ref-21"></a>

**21. [Exact and Asymptotic Results on Coarse Ricci Curvature of Graphs](https://doi.org/10.1016/j.disc.2014.08.012)**  
Bhaswar B. Bhattacharya, Sumit Mukherjee (2015). *Discrete Mathematics 338, 23-42* · [arXiv](https://arxiv.org/abs/1306.6741) · `BhattacharyaMukherjee2015`  
Uses matchings between neighborhoods for transport bounds, including bipartite and large-girth settings.

<a id="ref-22"></a>

**22. [Ollivier-Ricci idleness functions of graphs](https://doi.org/10.1137/17M1134469)**  
David Bourne, David Cushing, Shiping Liu, Florentin Münch, Norbert Peyerimhoff (2018). *SIAM Journal on Discrete Mathematics 32, 1408-1424* · [arXiv](https://arxiv.org/abs/1704.04398) · `BourneEtAl2018`  
Theorem 1.1 describes the final linear interval of the idleness function. It gives an exact shortcut for the derivative.

<a id="ref-23"></a>

**23. [Ollivier Ricci curvature for general graph Laplacians: Heat equation, Laplacian comparison, non-explosion and diameter bounds](https://doi.org/10.1016/j.aim.2019.106759)**  
Florentin Münch, Radoslaw K. Wojciechowski (2019). *Advances in Mathematics 356, 106759* · [arXiv](https://arxiv.org/abs/1712.00875) · `MunchWojciechowski2019`  
Rewrites infinitesimal transport as a Laplacian inequality for extremal Lipschitz functions on weighted graphs.

<a id="ref-24"></a>

**24. [Ollivier-Ricci curvature and the spectrum of the normalized graph Laplace operator](https://doi.org/10.4310/MRL.2012.v19.n6.a2)**  
Frank Bauer, Jürgen Jost, Shiping Liu (2012). *Mathematical Research Letters 19, 1185-1205* · [arXiv](https://arxiv.org/abs/1105.3803) · `BauerJostLiu2012`  
Uses neighborhood graphs to extract normalized spectral estimates from transport at several time scales.

### Laplacians and curvature-dimension bounds

<a id="ref-25"></a>

**25. [Diffusions hypercontractives](https://numdam.org/item/SPS_1985__19__177_0/)**  
Dominique Bakry, Michel Émery (1985). *Séminaire de Probabilités 19, 177-206* · `BakryEmery1985`  
The diffusion framework behind the iterated carré du champ. Check each chain rule before transferring it to jumps.

<a id="ref-26"></a>

**26. [Curvature of nonlocal Markov generators](https://doi.org/10.1017/9781009701761.020)**  
Michael Schmuckenschläger (1999). *Convex Geometric Analysis 34, 189-198* · [PDF](https://library.slmath.org/books/Book34/files/schmuck1.pdf) · `Schmuckenschlaeger1999`  
An early extension of curvature-dimension inequalities to nonlocal generators, explicitly including graphs.

<a id="ref-27"></a>

**27. [Ricci curvature and eigenvalue estimate on locally finite graphs](https://doi.org/10.4310/MRL.2010.v17.n2.a13)**  
Yong Lin, Shing-Tung Yau (2010). *Mathematical Research Letters 17, 343-356* · [PDF](https://archive.intlpress.com/site/pub/files/_fulltext/journals/mrl/2010/0017/0002/MRL-2010-0017-0002-a013.pdf) · `LinYau2010`  
Connects graph curvature-dimension bounds with eigenvalue estimates. Check the normalized Laplacian convention.

<a id="ref-28"></a>

**28. [Li-Yau inequality on graphs](https://doi.org/10.4310/jdg/1424880980)**  
Frank Bauer, Paul Horn, Yong Lin, Gabor Lippner, Dan Mangoubi, Shing-Tung Yau (2015). *Journal of Differential Geometry 99, 359-405* · [arXiv](https://arxiv.org/abs/1306.2561) · `BauerEtAl2015`  
Develops a modified curvature condition to recover heat equation gradient estimates despite the missing diffusion chain rule.

<a id="ref-29"></a>

**29. [Bakry-Émery curvature functions on graphs](https://doi.org/10.4153/CJM-2018-015-4)**  
David Cushing, Shiping Liu, Norbert Peyerimhoff (2020). *Canadian Journal of Mathematics 72, 89-143* · [arXiv](https://arxiv.org/abs/1606.01496) · `CushingLiuPeyerimhoff2020`  
Studies the best curvature at a vertex as a function of the dimension parameter and describes Cartesian products.

<a id="ref-30"></a>

**30. [Bakry-Émery curvature and diameter bounds on graphs](https://doi.org/10.1007/s00526-018-1334-x)**  
Shiping Liu, Florentin Münch, Norbert Peyerimhoff (2018). *Calculus of Variations and Partial Differential Equations 57, 67* · [arXiv](https://arxiv.org/abs/1608.07778) · `LiuMunchPeyerimhoff2018`  
Theorem 2.1 bounds intrinsic distances using the heat semigroup. Converting to hop distance needs degree control.

<a id="ref-31"></a>

**31. [Bakry-Émery curvature on graphs as an eigenvalue problem](https://doi.org/10.1007/s00526-021-02179-z)**  
David Cushing, Supanat Kamtue, Shiping Liu, Norbert Peyerimhoff (2022). *Calculus of Variations and Partial Differential Equations 61, 62* · [arXiv](https://arxiv.org/abs/2102.08687) · `CushingEtAl2022`  
Eliminates the variables at distance two by a Schur complement and reduces local curvature to an eigenvalue.

<a id="ref-32"></a>

**32. [Rigidity properties of the hypercube via Bakry-Émery curvature](https://doi.org/10.1007/s00208-022-02537-y)**  
Shiping Liu, Florentin Münch, Norbert Peyerimhoff (2024). *Mathematische Annalen 388, 1225-1259* · [arXiv](https://arxiv.org/abs/1705.06789) · `LiuMunchPeyerimhoff2024`  
Investigates equality in diameter and spectral bounds. Pay attention to the multiplicity assumption in spectral rigidity.

### Entropy and comparisons

<a id="ref-33"></a>

**33. [Gradient flows of the entropy for finite Markov chains](https://doi.org/10.1016/j.jfa.2011.06.009)**  
Jan Maas (2011). *Journal of Functional Analysis 261, 2250-2292* · [arXiv](https://arxiv.org/abs/1102.5238) · `Maas2011`  
Builds a transport metric on densities for which the heat equation is the gradient flow of entropy.

<a id="ref-34"></a>

**34. [Ricci curvature of finite Markov chains via convexity of the entropy](https://doi.org/10.1007/s00205-012-0554-z)**  
Matthias Erbar, Jan Maas (2012). *Archive for Rational Mechanics and Analysis 206, 997-1038* · [arXiv](https://arxiv.org/abs/1111.2687) · `ErbarMaas2012`  
Defines entropic Ricci bounds by geodesic convexity. Theorems 1.3 and 1.5 cover products and functional inequalities.

<a id="ref-35"></a>

**35. [Geodesic convexity of the relative entropy in reversible Markov chains](https://doi.org/10.1007/s00526-012-0538-8)**  
Alexander Mielke (2013). *Calculus of Variations and Partial Differential Equations 48, 1-31* · [PDF](https://www.wias-berlin.de/people/mielke/preprints/Mielke_GCM120613_acc.pdf) · `Mielke2013`  
Derives entropy convexity criteria in the reversible jump-process setting. Useful for the Hessian viewpoint.

<a id="ref-36"></a>

**36. [Entropic Ricci curvature bounds for discrete interacting systems](https://doi.org/10.1214/15-AAP1133)**  
Max Fathi, Jan Maas (2016). *Annals of Applied Probability 26, 1774-1806* · [arXiv](https://arxiv.org/abs/1501.00562) · `FathiMaas2016`  
Develops a discrete Bochner method for lower bounds on interacting chains, including zero-range processes.

<a id="ref-37"></a>

**37. [Curvatures, graph products and Ricci flatness](https://doi.org/10.1002/jgt.22630)**  
David Cushing, Supanat Kamtue, Riikka Kangaslampi, Shiping Liu, Norbert Peyerimhoff (2021). *Journal of Graph Theory 96, 522-553* · [arXiv](https://arxiv.org/abs/1909.11565) · `CushingEtAl2021`  
Gives a conditional implication from nonnegative transport curvature to Bakry-Émery curvature and tests its hypotheses.

<a id="ref-38"></a>

**38. [Entropic curvature not comparable to other curvatures - or is it?](https://arxiv.org/abs/2404.04581)**  
Supanat Kamtue, Shiping Liu, Florentin Münch, Norbert Peyerimhoff (2024). *arXiv 2404.04581* · `KamtueEtAl2024`  
Studies a family of means, perturbation estimates and examples that separate different curvature bounds.

<a id="ref-39"></a>

**39. [Intertwining Curvature Bounds for Graphs and Quantum Markov Semigroups](https://arxiv.org/abs/2401.05179)**  
Florentin Münch, Melchior Wirth, Haonan Zhang (2024). *arXiv 2401.05179* · `MunchWirthZhang2024`  
Introduces a stronger intertwining condition that implies both entropic and Bakry-Émery lower bounds.

<a id="ref-40"></a>

**40. [A Comparative Study of Curvature on Trees](https://arxiv.org/abs/2412.20661)**  
Sawyer Jack Robertson (2024). *arXiv 2412.20661* · `Robertson2024`  
Works out three definitions on trees. A useful place to see where degree and metric information enter differently.

### Resistance, distance and curvature flows

<a id="ref-41"></a>

**41. [Discrete curvature on graphs from the effective resistance](https://doi.org/10.1088/2632-072x/ac730d)**  
Karel Devriendt, Renaud Lambiotte (2022). *Journal of Physics: Complexity 3, 025008* · [arXiv](https://arxiv.org/abs/2201.06385) · `DevriendtLambiotte2022`  
Definitions 1 and 2 derive vertex and link quantities from effective resistance. Compare the bridge and cycle cases.

<a id="ref-42"></a>

**42. [Curvature on Graphs via Equilibrium Measures](https://doi.org/10.1002/jgt.22925)**  
Stefan Steinerberger (2023). *Journal of Graph Theory 103, 415-436* · [arXiv](https://arxiv.org/abs/2202.01658) · `Steinerberger2023`  
Uses an equilibrium problem for shortest-path distances. Section 1.2 discusses existence and uniqueness.

<a id="ref-43"></a>

**43. [Graph curvature via resistance distance](https://doi.org/10.1016/j.dam.2024.01.012)**  
Karel Devriendt, Andrea Ottolini, Stefan Steinerberger (2024). *Discrete Applied Mathematics 348, 68-78* · [arXiv](https://arxiv.org/abs/2302.06021) · `DevriendtEtAl2024`  
Uses the inverse resistance distance matrix and proves spectral, diameter and commute-time bounds.

<a id="ref-44"></a>

**44. [Characterizing Complex Networks with Forman-Ricci Curvature and Associated Geometric Flows](https://doi.org/10.1093/comnet/cnw030)**  
Melanie Weber, Emil Saucan, Jürgen Jost (2017). *Journal of Complex Networks 5, 527-550* · [arXiv](https://arxiv.org/abs/1607.08654) · `WeberSaucanJost2017`  
Studies the evolution of Forman curvature as a way of tracking edge structure in static and dynamic networks.

<a id="ref-45"></a>

**45. [Community Detection on Networks with Ricci Flow](https://doi.org/10.1038/s41598-019-46380-9)**  
Chien-Chun Ni, Yu-Yao Lin, Feng Luo, Jie Gao (2019). *Scientific Reports 9, 9984* · [arXiv](https://arxiv.org/abs/1907.03993) · `NiEtAl2019`  
Updates graph distances by Ollivier curvature and cuts long edges for community detection.

<a id="ref-46"></a>

**46. [Ollivier Ricci-flow on weighted graphs](https://doi.org/10.1353/ajm.2024.a944362)**  
Shuliang Bai, Yong Lin, Linyuan Lu, Zhiyu Wang, Shing-Tung Yau (2024). *American Journal of Mathematics 146, 1723-1747* · [arXiv](https://arxiv.org/abs/2010.01802) · `BaiEtAl2024`  
Establishes existence and uniqueness for a continuous normalized flow, then examines paths and stars.

<a id="ref-47"></a>

**47. [Bakry-Émery curvature sharpness and curvature flow in finite weighted graphs: theory](https://doi.org/10.1007/s00229-024-01606-7)**  
David Cushing, Supanat Kamtue, Shiping Liu, Florentin Münch, Norbert Peyerimhoff, Hugo Benedict Snodgrass (2025). *Manuscripta Mathematica 176, 11* · [arXiv](https://arxiv.org/abs/2204.10064) · `CushingEtAl2025`  
Evolves transition probabilities with a Bakry-Émery curvature flow and characterizes limits when they exist.

<a id="ref-48"></a>

**48. [A Ricci flow on graphs from effective resistance](https://doi.org/10.4310/JOC.250923002737)**  
Aleyah Dawkins, Vishal Gupta, Mark Kempton, William Linz, Jeremy Quail, Harry Richman, Zachary Stier (2025). *Journal of Combinatorics 16, 553-573* · [arXiv](https://arxiv.org/abs/2403.01151) · `DawkinsEtAl2025`  
Introduces Ricci-Foster curvature and studies short-time existence and preservation of nonnegativity for its flow.

### Rigidity, growth and limits

<a id="ref-49"></a>

**49. [Rigidity of the Bonnet-Myers inequality for graphs with respect to Ollivier Ricci curvature](https://doi.org/10.1016/j.aim.2020.107188)**  
David Cushing, Supanat Kamtue, Jack Koolen, Shiping Liu, Florentin Münch, Norbert Peyerimhoff (2020). *Advances in Mathematics 369, 107188* · [arXiv](https://arxiv.org/abs/1807.02384) · `CushingEtAl2020`  
Classifies self-centered graphs attaining the transport diameter bound. The self-centered hypothesis is important.

<a id="ref-50"></a>

**50. [Sparse expanders have negative curvature](https://doi.org/10.1007/s00039-022-00618-3)**  
Justin Salez (2022). *Geometric and Functional Analysis 32, 1486-1513* · [arXiv](https://arxiv.org/abs/2101.08242) · `Salez2022`  
Rules out bounded-degree expander families with nonnegative Ollivier curvature via random rooted graph limits.

<a id="ref-51"></a>

**51. [Ollivier curvature of random geometric graphs converges to Ricci curvature of their Riemannian manifolds](https://doi.org/10.1007/s00454-023-00507-y)**  
Pim van der Hoorn, Gabor Lippner, Carlo Trugenberger, Dmitri Krioukov (2023). *Discrete & Computational Geometry 70, 671-712* · [arXiv](https://arxiv.org/abs/2009.04306) · `VanDerHoornEtAl2023`  
Proves convergence after scaling and using suitable mesoscopic neighborhoods in random geometric graphs.

<a id="ref-52"></a>

**52. [Betti number estimates for non-negatively curved graphs](https://arxiv.org/abs/2503.11222)**  
Moritz Hehl, Florentin Münch (2025). *arXiv 2503.11222* · `HehlMunch2025`  
Proves Betti number bounds under nonnegative curvature. Track which cycles are filled and which homology is used.

<a id="ref-53"></a>

**53. [Transitive graphs of non-negative Ollivier-Ricci curvature have polynomial growth](https://arxiv.org/abs/2512.03968)**  
Camillo Brena, Tom Hutchcroft, Florentin Münch (2025). *arXiv 2512.03968* · `BrenaEtAl2025`  
The revised version proves polynomial growth for transitive graphs and gives further bounds in the finite setting.

<a id="ref-54"></a>

**54. [Bounded-degree graphs with nonnegative Ollivier-Ricci curvature have polynomial volume growth](https://arxiv.org/abs/2612.08697)**  
Shuliang Bai, Haoxuan Cheng, Bobo Hua (2026). *arXiv 2612.08697* · `BaiChengHua2026`  
Theorem 1.2 gives polynomial ball growth for bounded-degree graphs with nonnegative Lin-Lu-Yau curvature.

<a id="ref-55"></a>

**55. [Optimal spectral rigidity of the hypercube via Bakry-Émery curvature](https://arxiv.org/abs/2606.08006)**  
Yanlong Ding, Shiping Liu, Chiyu Zhou (2026). *arXiv 2606.08006* · `DingLiuZhou2026`  
Sharpens the spectral multiplicity criterion for hypercube rigidity with the unnormalized Laplacian.

<a id="ref-56"></a>

**56. [The weighted Forman and Lin-Lu-Yau Ricci flow on graphs](https://arxiv.org/abs/2601.02673)**  
Shuliang Bai, Shuang Liu, Xin Lai (2026). *arXiv 2601.02673* · `BaiLiuLai2026`  
Compares two weighted flows with fixed transition measures, proving agreement and normalized convergence on trees.

### Graph learning and reconstruction

<a id="ref-57"></a>

**57. [Understanding over-squashing and bottlenecks on graphs via curvature](https://openreview.net/forum?id=7UmjRGzp-A)**  
Jake Topping, Francesco Di Giovanni, Benjamin Paul Chamberlain, Xiaowen Dong, Michael M. Bronstein (2022). *International Conference on Learning Representations* · [arXiv](https://arxiv.org/abs/2111.14522) · `ToppingEtAl2022`  
Balanced Forman curvature uses degree normalization and square participation. See Theorem 2 for its transport comparison.

<a id="ref-58"></a>

**58. [Revisiting Over-smoothing and Over-squashing Using Ollivier-Ricci Curvature](https://proceedings.mlr.press/v202/nguyen23c.html)**  
Khang Nguyen, Nong Minh Hieu, Vinh Duc Nguyen, Nhat Ho, Stanley Osher, Tan Minh Nguyen (2023). *Proceedings of the 40th International Conference on Machine Learning 202, 25956-25979* · [arXiv](https://arxiv.org/abs/2211.15779) · `NguyenEtAl2023`  
Studies how very high or low transport curvature affects message passing under specific layer assumptions.

<a id="ref-59"></a>

**59. [Curvature Filtrations for Graph Generative Model Evaluation](https://proceedings.neurips.cc/paper_files/paper/2023/hash/c710d6b4507e70c6332bee871b8d1ca5-Abstract-Conference.html)**  
Joshua Southern, Jeremy Wayland, Michael Bronstein, Bastian Rieck (2023). *Advances in Neural Information Processing Systems 36* · [arXiv](https://arxiv.org/abs/2301.12906) · `SouthernEtAl2023`  
Combines edge curvatures with persistent homology to assess generated graphs. Edge placement enters through the filtration.

<a id="ref-60"></a>

**60. [Bakry-Émery-Ricci curvature: An alternative network geometry measure in the expanding toolbox of graph Ricci curvatures](https://doi.org/10.1093/comnet/cnae019)**  
Madhumita Mondal, Areejit Samal, Florentin Münch, Jürgen Jost (2024). *Journal of Complex Networks 12, cnae019* · [arXiv](https://arxiv.org/abs/2402.06616) · `MondalEtAl2024`  
Tests vertex Bakry-Émery curvature on networks and compares it empirically with edge-based alternatives.

<a id="ref-61"></a>

**61. [The Effectiveness of Curvature-Based Rewiring and the Role of Hyperparameters in GNNs Revisited](https://proceedings.iclr.cc/paper_files/paper/2025/file/ea7c7e886d48dd3a3a799819c8095012-Paper-Conference.pdf)**  
Floriano Tori, Vincent Holst, Vincent Ginis (2025). *International Conference on Learning Representations* · [arXiv](https://arxiv.org/abs/2407.09381) · `ToriEtAl2025`  
Reassesses gains from rewiring under hyperparameter tuning. Useful for designing controlled ablations.

<a id="ref-62"></a>

**62. [Rethinking the Gold Standard: Why Discrete Curvature Fails to Fully Capture Over-squashing in GNNs?](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0850848de2a37c65a055bf489ba63480-Abstract-Conference.html)**  
Jialong Chen, Bowen Deng, Zibin Zheng, Chuan Chen (2026). *International Conference on Learning Representations* · `ChenEtAl2026`  
Constructs examples of severe over-squashing with positive curvature. A curvature threshold can miss bottlenecks.

<a id="ref-63"></a>

**63. [Edgewise Envelopes Between Balanced Forman and Ollivier-Ricci Curvature](https://arxiv.org/abs/2603.13535)**  
Giorgio Micaletto, Tebe Nigrelli (2026). *arXiv 2603.13535* · `MicalettoNigrelli2026`  
Develops bounds relating balanced Forman and transport curvature with local matching information.

<a id="ref-64"></a>

**64. [Markov and lattice bases for Forman-Ricci curvature of graphs](https://arxiv.org/abs/2608.01929)**  
Jane Ivy Coons, Giulio Zucal (2026). *arXiv 2608.01929* · `CoonsZucal2026`  
Shows why exact sampling with prescribed degrees and ordinary Forman values can require large Markov moves.

### Ricci-flat graphs and classification

<a id="ref-65"></a>

**65. [Ricci-flat graphs with girth at least five](https://doi.org/10.4310/CAG.2014.v22.n4.a3)**  
Yong Lin, Linyuan Lu, Shing-Tung Yau (2014). *Communications in Analysis and Geometry 22, 671-687* · [arXiv](https://arxiv.org/abs/1301.0102) · `LinLuYau2014`  
Introduces a structural classification for girth at least five. Use Theorem 1 with the correction in [\[66\]](#ref-66).

<a id="ref-66"></a>

**66. [Erratum for Ricci-flat graphs with girth at least five](https://doi.org/10.4310/CAG.2021.v29.n8.a2)**  
David Cushing, Riikka Kangaslampi, Yong Lin, Shiping Liu, Linyuan Lu, Shing-Tung Yau (2021). *Communications in Analysis and Geometry 29, 1775-1781* · [arXiv](https://arxiv.org/abs/1802.02979) · `CushingEtAl2021Erratum`  
Adds the Triplex graph and identifies the unwarranted assumption about pentagonal faces in the original proof.

<a id="ref-67"></a>

**67. [Ricci-flat cubic graphs with girth five](https://doi.org/10.4310/CAG.2021.v29.n7.a3)**  
David Cushing, Riikka Kangaslampi, Yong Lin, Shiping Liu, Linyuan Lu, Shing-Tung Yau (2021). *Communications in Analysis and Geometry 29, 1559-1570* · [arXiv](https://arxiv.org/abs/1802.02982) · `CushingEtAl2021Cubic`  
Provides a separate classification proof for the three connected cubic cases with girth at least five.

<a id="ref-68"></a>

**68. [The Graph Curvature Calculator and the curvatures of cubic graphs](https://doi.org/10.1080/10586458.2019.1660740)**  
David Cushing, Riikka Kangaslampi, Valtteri Lipiäinen, Shiping Liu, George William Stagg (2022). *Experimental Mathematics 31, 583-595* · [arXiv](https://arxiv.org/abs/1712.03033) · `CushingEtAl2022Cubic`  
Compares cubic graphs with nonnegative Bakry-Émery and zero-idleness Ollivier curvature. Idleness matters here.

<a id="ref-69"></a>

**69. [Ricci-flat graphs with maximum degree at most 4](https://doi.org/10.4310/AJM.2021.v25.n6.a1)**  
Shuliang Bai, Linyuan Lu, Shing-Tung Yau (2021). *Asian Journal of Mathematics 25, 757-814* · [arXiv](https://arxiv.org/abs/2103.00941) · `BaiLuYau2021`  
Studies Lin-Lu-Yau flatness under a maximum degree bound of four, allowing short cycles.

<a id="ref-70"></a>

**70. [Graphs with nonnegative Ricci curvature and maximum degree at most 3](https://arxiv.org/abs/2110.06489)**  
Fengwen Han, Tao Wang (2021). *arXiv 2110.06489* · `HanWang2021`  
Classifies nonnegative Lin-Lu-Yau curvature for maximum degree three or less and diameter at least six.

<a id="ref-71"></a>

**71. [Ollivier-Ricci curvature of regular graphs](https://arxiv.org/abs/2407.08854)**  
Moritz Hehl (2024). *arXiv 2407.08854* · `Hehl2024`  
Reduces regular-graph transport to optimal assignments and compares fixed idleness to the limiting derivative.

<a id="ref-72"></a>

**72. [Graphs with Lin-Lu-Yau curvature at least one and regular bone-idle graphs](https://doi.org/10.1007/s00526-025-03052-z)**  
Moritz Hehl (2025). *Calculus of Variations and Partial Differential Equations 64, 196* · [arXiv](https://arxiv.org/abs/2411.12772) · `Hehl2025`  
Characterizes curvature at least one and studies regular graphs on which curvature vanishes for every idleness.
