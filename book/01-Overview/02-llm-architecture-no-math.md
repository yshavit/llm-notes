# The LLM Architecture, Without Math

:::{status} 1
:::

By the end of this chapter, you'll have a good grasp on the general shape of a GPT 2.5-style LLM. You won't know the math, but you'll know the operations and how they mechanically fit together fairly concretely. If that's all you're looking for, this chapter may be all you need to sate your curiosity!

:::{note} This chapter is optional
On the other hand, if you prefer to learn things from the bottom up, you may want to skip this chapter; the next section of the book, "The LLM Architecture", covers everything this chapter does but in greater detail.
:::

## Goals for this chapter

This chapter is structured in four parts:

1. **The math, without the math**: I'll start with a mathless description of the basic operations. For this, we're not interested in the specifics of how the operations work, but just their shapes. It turns out that'll be enough to give a good sense of how data flows through.
2. **High-level overview**: Then, I'll give an overview of the components and where they slot into the architecture. This will be light on details; it's just to help give context for the next sections.
3. **The components**: Next, I'll dig into the details of the specific components. For each one, I'll use the mathless math to describe the component's parts and how data flows through them.
4. **How it fits together**: Finally, I'll revisit the high-level architecture, but now in more detail. This section will fill in some of the rationale and hand-waving from the high-level view. It'll also talk about the all-important {dfn}`prompt caching` that you may have heard about.

This chapter does assume you've read [the previous chapter](./01-overview-of-llms.md) for some of the fundamental terminology, but it doesn't assume anything more than that.

## The math, without the math

Even though this chapter will steer away from the details of the math, we do want to get a bit more concrete than hand-wavingly saying "and then some magical math happens." To help us strike a middle ground, it's useful to know a handful of mathematical concepts, and the _shape_ of how they fit together. We don't need to know particulars; you'll see what I mean by the shape momentarily.

### The cast of characters

We'll be working with three kinds of operands:

1. {dfn}`Scalars` are just numbers, like $1$ or $0.27$.
2. {dfn}`Vectors` are lists of things --- often of scalars, but really of anything. For example, $\begin{bmatrix}1 & 2 & 3 \end{bmatrix}$.

   The vectors we'll see in our LLMs will all either be vectors of scalars, or vectors of vectors-of-scalars:

   $$
   \begin{bmatrix}\begin{bmatrix}1 & 2 & 3 \end{bmatrix} & \begin{bmatrix}4 & 5 & 6 \end{bmatrix} \end{bmatrix}
   $$

   The number of elements in a vector is its {dfn}`dimensionality`.

3. {dfn}`Matrices` are 2-dimensional grids of scalars:

   $$
   \begin{bmatrix}4 & 5 & 6 \\ 7 & 8 & 9 \end{bmatrix}
   $$

   When we specify the size of a matrix, we write it as $m \times n$, where $m$ is the matrix's number of rows, and $n$ is the number of columns. The matrix above, for example, is $2 \times 3$.

We can also think of vectors as a special case of matrices, where one of the sides has length 1. (It doesn't matter which side we set to 1, but for our purposes, we'll always set the rows to 1 and the columns as $n$.)

(vector-or-matrix)=
:::{drawio} images/no-math/vector-or-matrix
:::

(how-we-use-scalars-and-vectors)=
+++
Generally speaking, we'll use each of these in distinct ways:

- **Scalars** describe quantitatively **how much** of something: think of it as being like asking "on a scale of 1 to 10, ..."
- **Vectors** describe the qualitative **how** or **what** of something: "how do you feel?" or "what are you thinking about?"
- **Matrices** are the **brains** of the LLM; they're how it thinks about the "how"/"what"-vectors that flow through it.
+++

:::{seealso} Tensors
:class: dropdown

You may have heard about "tensors" in the context of AI. A tensor is the generalization of scalars, vectors, and matrices.

Consider that a vector needs one number to identify its elements, which we call its {dfn}`index`: $V_1$ is the first element, $V_{2}$ is its second, and so on.

Similarly, a matrix needs _two_ numbers to identify each element: $A_{1,1}$ represents the element at row 1, column 1; $A_{1, 2}$ represents the element at row 1, column 2, and so on.

And on the other side, scalars need zero numbers to identify their elements: a scalar $123$ is just itself.

So:

| Object | Number of indices |
|--------|-------------------|
| Scalar | 0                 |
| Vector | 1                 |
| Matrix | 2                 |

The natural question is: "could we have an object with 3 indices? 4? More?" And the answer is: yes! The abstraction of "some object that requires $r$ indices to identify an individual element" is called a tensor, and $r$ is called its {dfn}`rank`.

| Object | a.k.a         |
|--------|---------------|
| Scalar | rank-0 tensor |
| Vector | rank-1 tensor |
| Matrix | rank-2 tensor |

Tensors with rank $\ge 3$ don't have special names.

In LLMs, these higher-ranked tensors are used for batching and parallelization. For example, a rank-3 tensor $T_{h, r, c}$ gets treated as $h$ matrices, each size $r \times c$. This is especially useful for processing within GPUs, which can perform that batching efficiently and in parallel.

In this chapter, we won't worry ourselves with these optimizations, so we only need scalars, vectors, and matrices.
:::

### The operations

Next, we have a handful of operations on these operands:

(no-math-operations)=
1. {dfn}`Dot products` take two equal-length vectors of scalars, and turn them into a single scalar. We traditionally print the first matrix horizontally and the second vertically, but that doesn't actually matter.

   :::{drawio} images/no-math/dot-products
   :::

2. {dfn}`Matrix multiplication` takes two matrices, and produces a third. The first matrix’s number of columns has to equal the second matrix’s number of rows; and then the result has the same number of rows as the first matrix, and the same number of columns as the second. It sounds complicated, but visually it's not that bad:

   (no-math-matrix-multiplication)=
   :::{drawio} images/no-math/matrix-mult
   :::

3. {dfn}`Transposition` takes a single matrix, and just swaps its rows and columns:

   :::{drawio} images/no-math/transpose
   :::

4. Finally, {dfn}`matrix addition` takes two equal-sized matrices and just adds their corresponding elements:

   :::{drawio} images/no-math/matrix-add
   :::

In this chapter, we won't worry ourselves with how dot products and matrix multiplication actually work; just their shapes are enough.

## High-level overview

Let's build a progressively more detailed (but still very high-level) picture of the shape of our inference engine. This will help us get grounded in the overall direction, before we dig into the individual components.

### Space-station view

We'll start the ultra-high view: just the inputs, a black box of math, and outputs.

- The input is a vector of vectors.
  - Each element in the "outer" vector corresponds to one token in the input.
  - These are called the {dfn}`input embeddings`.
- The output is also a vector of vectors --- but with very different meanings for the inner vectors.
  - Each element in the outer vector is the prediction for the corresponding token's next-token.
  - These predictions are called {dfn}`logits`.

:::{drawio} images/no-math/high-level-1
:::

Let's look at the input embeddings and output logits in a bit more detail.

#### Input embeddings

Each input token gets translated into an input embedding, which is a $d$-dimensional vector. (The dimensionality $d$ just describes how much we know about each token. The LLM designers tune this: bigger numbers mean the LLM learns more nuance, but requires more compute power and memory.) It combines two pieces of information: the token, and its position within the input. Both of those pieces of information are just trivially looked up in a dictionary based on what the LLM learned during training.

For example, take the phrase:

> time after time

Let's say that our LLM has learned the following token values:

$$
\begin{array}{lcl}
\text{time}  & = & \begin{bmatrix}1.0 & 2.0 & 3.0 \; \dots\end{bmatrix} \\[0.5em]
\text{after} & = & \begin{bmatrix}5.0 & 6.0 & 7.0 \; \dots\end{bmatrix} \\[0.5em]
             & \dots
\end{array}
$$

:::{aside}
None of the values in this section are realistic values. I'm only choosing them because it makes things easier to follow.
:::

And the following position values:

$$
\begin{array}{lcl}
1^{\text{st}}\text{ word} & = & \begin{bmatrix}0.1 & 0.2 & 0.3 \; \dots\end{bmatrix} \\[0.5em]
2^{\text{nd}}\text{ word} & = & \begin{bmatrix}0.4 & 0.5 & 0.6 \; \dots\end{bmatrix} \\[0.5em]
3^{\text{rd}}\text{ word} & = & \begin{bmatrix}0.7 & 0.8 & 0.9 \; \dots\end{bmatrix} \\[0.5em]
                          & \dots
\end{array}
$$

Each token's input embedding just adds the vectors for token and value. So:

$$
\begin{array}{rcll}
\text{(first)}\texttt{ "time"}   & = & \begin{bmatrix}1.0 & 2.0 & 3.0 \; \dots\end{bmatrix} & + \begin{bmatrix}0.1 & 0.2 & 0.3 & \; \dots\end{bmatrix} \\[0.5em]
                                 & = & \begin{bmatrix}1.1 & 2.2 & 3.3 \; \dots\end{bmatrix} & \\[1.5em]
             \texttt{ "after"}   & = & \begin{bmatrix}5.0 & 6.0 & 7.0 \; \dots\end{bmatrix} & + \begin{bmatrix}0.4 & 0.5 & 0.6 & \; \dots\end{bmatrix} \\[0.5em]
                                 & = & \begin{bmatrix}5.4 & 6.5 & 7.6 \; \dots\end{bmatrix} & \\[1.5em]
\text{(second)}\texttt{ "time"}  & = & \begin{bmatrix}1.0 & 2.0 & 3.0 \; \dots\end{bmatrix} & + \begin{bmatrix}0.7 & 0.8 & 0.9 & \; \dots\end{bmatrix} \\[0.5em]
                                 & = & \begin{bmatrix}1.7 & 2.8 & 3.9 \; \dots\end{bmatrix} & \\[1.5em]
\end{array}
$$

Note that the two instances of $\texttt{"time"}$ used the same token values, but each one used its corresponding (different) position values.

:::{note} Terminology details
:class: simple dropdown
The token values (without position) are called {dfn}`token embeddings`, and the position values are {dfn}`position embeddings`. "Embedding" here just means "a vector that encodes what we know."

$$
\text{input embedding} = \text{token embedding} + \text{position embedding}
$$
:::

(output-logits)=
#### Output logits

The result of the LLM's inference is a vector of vectors: one vector per input token, whose value is a vector of logits that predicts that input's next token.

Each of those prediction vectors is a $v$-dimensional vector, where $v$ is the number of tokens the LLM knows about (very loosely, the number of words it knows). We imagine sorting the tokens alphabetically; then, the value of each value in this $v$-vector is how likely the corresponding token is to be the next token.

For example, let's say we had an LLM that knew only five words:

$$
\begin{bmatrix} \texttt{aardvark} & \texttt{cat} & \texttt{fox} & \texttt{stoat} & \texttt{wolf} \end{bmatrix}
$$

Then, if the $v$-vector of logits for a given token is:

$$
\begin{bmatrix} 1.6\%, & 2.2\%, & 93\%, & 1.4\%, & 1.8\% \end{bmatrix}
$$

...it means the LLM has calculated that there's a 93% chance that the next token is "fox", a 2.2% chance it's "cat", and so on.

Note that every token in the input gets a prediction. This is useful during training, but at inference we only care about the last prediction; we simply ignore the others.

:::{note} The above is a bit inaccurate!
:class: simple
Logits aren't actually probabilities: they're unnormalized scores. Each one can be essentially any real number --- positive or negative --- and they don't have to sum to 100%. The LLM architecture applies a function called {dfn}`softmax`, which translates the logits vector into a vector of probabilities.

Since we're not interested in that level of detail, I'm just going to call the "logits that then get normalized into probabilities" combination "logits" in this chapter.
:::

#### In summary

:::{tip} Important!
:class: simple
Did I lose you a bit with the math? Here's where to snap back.
:::

- Our inputs are a bunch of $d$-vectors, one per input. These encode what we trivially know about the input (its token and position).
  - $d$ is the {dfn}`embedding dimension` --- basically, how much information we can learn about any given token.
- Our outputs are a bunch of $v$-vectors, one per input. These encode our predictions for each input (its logits).
  - $v$ is the vocabulary size: how many tokens does this LLM know.

### Airplane-level view

Let's zoom in a bit and start to get some resolution into that "matrix math and stuff" stand-in. Inside that bubble are basically two main chunks: a series of {dfn}`transformer blocks`, followed by an output projection:

(airplane-level-architecture-diagram)=
:::{drawio} images/no-math/high-level-2
:::

We'll cover the transformer blocks more in the next sections. For now, all you need to know is that each one turns a $d$-vector into a different, but similarly-shaped $d$-vector. The first transformer's $d$-vectors are just the input embeddings; after that, each transformer's output is the next one's input.

(output-projection)=
#### Output projection

At the end of the chain of transformers, the contents of our original $d$-vector input embeddings have been changed quite a bit --- but they're still $d$-vectors. What we need, however, are $v$-vectors for the logits. How do we do that?

First, remember that we can [turn each vector into a matrix](#vector-or-matrix) where one of the sides is 1. So, let's turn our $d$-vectors into $1 \times d$, and our $v$-vectors into $1 \times v$. Now we just need a way to go from a $1 \times d$ matrix to a $v \times 1$ matrix:

:::{drawio} images/no-math/output-projection-unknown
:::

The [matrix multiplication described above](#no-math-matrix-multiplication) does exactly that. All we need is a $d \times v$ matrix, which we multiply our $1 \times d$ matrix by to get the $1 \times v$ matrix:

:::{drawio} images/no-math/output-projection
:::

The output projection is really just that simple!

### Bird's-eye view: transformer blocks

:::{aside}
I know, some birds fly higher than some airplanes. Metaphors are hard!
:::

Before we go into each component in depth, let's look at the transformer blocks. Each consists of three elements:

- a {dfn}`self-attention` layer (often called just "attention")
- a {dfn}`feed-forward network` (FFN) layer
- {dfn}`residual connections`

:::{drawio} images/no-math/high-level-transformer
:::

As I mentioned above, these work to transform one vector of $d$-vectors into another vector of $d$-vectors: the transformer layer changes the input's contents, but not its shape.

We'll cover the FFN and self-attention in more detail below. They're the heart of the LLM, and where all the tricky computation happens.

Both the FFN and self-attention layer take $d$-vectors as input and produce $d$-vectors as output. The {dfn}`residuals` aren't transformation layers, but short-circuiting connections between them. They're very simple: after each transformation layer (FFN or attention) does its thing, the residual takes each resulting $d$-vector and adds its corresponding original input $d$-vector. That's it!

:::{drawio} images/no-math/residuals
:::

It turns out that these simple residuals are extremely important! Without them, the FFN and attention layers have to learn two things at once: the "core" knowledge (like "cats are animals") as well as how to apply that knowledge to the input. Residuals keep the original piece of information ("cat"), letting the transformer block focus on augmenting that information rather than coming up with a whole new "cat-and-cats-are-also-animals" from scratch.

This ends up being particularly important when training LLMs with many transformer blocks. Since each block represents a chunk of learning, limiting the number of blocks in the LLM means there's a ceiling on how smart the LLM can be.

If you're interested in a deeper dive, [this YouTube video](https://www.youtube.com/watch?v=QgH9sr7G13Q) does a great job of walking through the history and visualizations.

:::::{note} Layer normalization
:class: simple
There's one more aspect to a transformer block: a function called layer normalization ({dfn}`LayerNorm` for short), which is applied to each token's representation twice per transformer block: once right before attention, and once right before the FFN.

:::{drawio} images/no-math/ffn-high-level-with-layernorm
:::

This layer normalizes all of the values to center them around 0 and in the same general ± range. That makes for a smoother transition between layers, which makes training more effective.
:::::

## The transformer components

### Feed-forward networks (FFNs)

Feed-forward networks (which I'll refer to as just FFNs from here on) are one of the oldest concepts in AI. They're also one of the most basic in terms of mechanics, so they're a good place to start as we dig into the transformer architecture.

:::{note}
Within a transformer, FFNs are the _second_ component, after attention. But FFNs are simpler, and a better introduction to ML concepts, so I'm putting them first in this chapter.
:::

:::{note} A note on precise terminology
:class: dropdown
FFN is technically a broad category of neural nets --- which themselves are a broad category of AI constructs that boil down to "a network of parameters that information flows through." The defining aspect of FFNs is that data always flows in one direction (as opposed to other neural nets, where it can loop).

In the context of modern, GPT-style LLMs, "FFN" almost always refers to a Multi-Layer Perceptron (MLP), which is one particular kind of FFN. It's a bit like if a car dealership that only sold hatchbacks referred to them as "vehicles": technically a broader category than what we're working with, but everyone knows what it means in context.

This is all to say that this section will describe MLPs, but I'll be referring to them as "FFNs." This is technically imprecise, but matches the standard terminology that everyone else uses (including researchers) when they talk about LLMs.
:::

The overall input to our FFN layer is the vector of $d$-vectors, but the FFN actually just works with each $d$-vector one at a time: it applies the same transformation to each. (In practice, GPUs can parallelize this extremely efficiently.)

:::{drawio} images/no-math/ffn-high-level
:::

Let's dig in and see how the FFN actually works. As above, we'll start high-level and zoom in.

An FFN consists of two or more transformations from one vector into another, in a chain. Each vector the chain produces is called a {dfn}`layer`: the last vector is called the {dfn}`output layer`, and all the ones before it are called {dfn}`hidden layers`. In general AI contexts, an FFN can have arbitrarily many hidden layers, but in LLM transformers, we almost always have just one. In GPT-2-style LLMs, the hidden layer has dimensionality $4d$, where $d$ is the size of the embedding vector we discussed above.

Here's how that looks, focusing on just one of the $d$-vector inputs (since, as mentioned above, the FFN works on each one separately):

:::{drawio} images/no-math/ffn-layers
:::

Now let's look at the transformations. Each scalar the layer that the transformation produces is called an {dfn}`activation` (for reasons we'll get to in a moment). Each of those activations is produced by a `neuron`, which takes the previous vector (either the FFN's input, or the hidden layer) as its input. For example, a GPT 2/3-style LLM's first transformation has $4d$ neurons, producing $4d$ activations, which are collectively referred to as the hidden layer.

Since each neuron takes the full previous vector as its input, the picture of connections can get very busy. To keep things simple, let's look at a transformation from a 2-dimensional input to a 3-dimensional layer:

:::{drawio} images/no-math/ffn-transformations
:::

So, now we just need a way to turn our 2-vector into a scalar. If you remember the math operations above, we already have a way to do just that: we just need another 2-vector, and we take the [dot-product](#no-math-operations) of the two vectors. Each neuron has its own 2-vector, which is called the {dfn}`weight vector`:

:::{drawio} images/no-math/ffn-dot-products
:::

(Remember that this is just our example of a transformation from a 2-dimensional layer to a 3-dimensional one. In general, to transform from an $I$-dimensional vector to an $R$-dimensional vector, you need $R$ neurons, each containing an $I$-dimensional vector.)

Note that the weight vectors connect every element of the input vector to every element of the output vector. This property is called {dfn}`fully connected`, and it's a crucial part of FFNs' functionality.

:::{seealso} That precise terminology again
:class: dropdown
If we're going by precise terminology, not all FFNs are fully connected. The fully-connectedness is one of the properties that define MLPs specifically.
:::

Unfortunately, this isn't quite enough. As mentioned above, we'll be stacking two of these layers together. Dot products are linear functions, which means that if we just chained each layer's transformation as we have it, each layer collapses. By way of analogy, consider a function that defines a two-layer transformation with just normal, scalar values:

$$
\text{output}(x) = \underbrace{\underbrace{x \cdot s}_{1^{\text{st}}\text{ layer}} \cdot t}_{2^{\text{nd}}\text{ layer}}
$$

Here, $x$ is the input, and $s$ and $t$ are the neuron's learned parameters across two layers ($s$ is the 1st layer's transformation, and $t$ is the second's). These parameters are effectively constants at inference, so we can define a constant $k = st$, and then simplify:

$$
\begin{align}
\text{output}(x) & = x \; s \; t \\
                 & = x \; (st) \\
                 & = x \; k
\end{align}
$$

...and you can see how our two parameters $s$ and $t$ collapse into a single one, $k$. This isn't just a math trick: it's a real problem. If you trained the model to find $s$ and $t$, their values would be correlated, and the overall information you'd gain would be as much as if you only had one parameter, $k$.

To get around this, every transformation except the last one passes the result of the dot product through an {dfn}`activation function` (that's why the neuron outputs are called activations). In principle, this can be any non-linear function. In practice, LLMs use functions that basically trim all negative values to 0 (or close to it), while keeping positive values relatively unchanged. The simplest of these is a function that literally just treats $y = x$ where $x > 0$, and $y = 0$ where $x \le 0$:

:::{drawio} images/ffn/relu
:::

If we put this activation function in our $\text{output}(x)$ function...

$$
\text{output}(x) = \text{activation}(x \; s) \; t
$$

...then we can no longer define a constant $k = st$, meaning that $s$ and $t$ can stay independent.

Okay, let's step back from the math and get back to our FFN transformation. Here's where the activation functions slot in:

:::{drawio} images/no-math/ffn-complete-neurons
:::

Each activation function is identical, and we just apply it separately to each dot product to get the neuron's activation.

Remember, all of this is just a single layer's transformation. But, since our LLM's FFN only has two layers --- one hidden, and one output --- the whole thing isn't too complicated. Let's see what the full thing looks like for a simple LLM with 2-dimensional embedding. (We'll use the GPT-2/3 implementation of the hidden layer being $4d$):

:::{drawio} images/no-math/ffn-final
:::

That's it! A real FFN is much wider --- the biggest of the GPT-3 variants has an embedding dimension $d$ of 12,288 --- but the principle is the same.

:::::{seealso} Epilogue
:class: dropdown
In terms of the conceptual data flow, everything above is correct. But in practice, FFNs aren't implemented in terms of dot products as I've shown; and in fact, they're not even really thought of in those terms, either.

To see what actually happens, let's first take another look at a single layer's operations, but with just a slightly different perspective. Instead of each dot product going directly into the activation function, I'm going to show the dot products' values, and then group them as a vector:

:::{drawio} images/no-math/ffn-intermediate-vector
:::

(I also removed the transformation's grouping box, just to simplify the diagram.)

Next, let's change our visual grouping of the weight vectors. We're not changing anything about the operations here, purely how we think of them. Instead of three separate vectors, we're now going to think of them as one collection of three vectors. At this point, we're not interested in the activation functions, so we'll just kinda dim them a bit.

:::{drawio} images/no-math/ffn-intermediate-groupings
:::

Lastly, let's focus on just the shapes of the three groupings --- the input 2-dimensional vector, the group of three 2-dimensional vectors, and the output 3-dimensional vector --- and rearrange them a bit:

:::{drawio} images/no-math/ffn-as-matrix
:::

If this reminds you of [matrix multiplication](#no-math-matrix-multiplication), it's no coincidence! Dot products are at the heart of matrix multiplication, and they're organized in exactly this way.

When FFNs are implemented, each layer (prior to its activation functions) just takes the input $a$-dimensional vector, treats it as a $1 \times a$ matrix, and multiplies it by an $a \times b$ {dfn}`weight matrix` to produce the $1 \times b$ matrix (which it then treats as a $b$-dimensional vector).

In a real implementation, we also add a {dfn}`bias vector` to the result of this matrix multiplication.

To see why, imagine fitting a function to a line. You wouldn't just want $f(x) = ax$ (where $a$ is the learned parameter you tune to fit the function). You'd want $f(x) = ax + b$, in case the line doesn't happen to go through the origin.

In an FFN's layer, $ax$ is the matrix multiplication, and $b$ is the bias vector. It works just the same way.

:::::

### Self-attention

:::{warning} Tricky stuff ahead
There's a lot going on in this section, so it may take a couple read-throughs and tracing through the steps. I'll try to walk it through as carefully as I can, but just be warned: if this seems hard to understand, it's because it is!
:::

After tokenization, the first step on our input embedding's journey is through the {dfn}`self-attention` mechanism. This part of the LLM specializes in figuring out the relationships between words. For example, it learns that we write "this part of the LLM" and not "this LLM the part of", or that "the child ate a pie" is a sentence about lunch, not flesh-eating pastries.

To do this, we look at all the pairs of tokens in the sentence: `("the", "child")`, `("the", "ate")`, and so on. Crucially, we want to consider each pair not in isolation, but in the overall context of the prompt: where the words are in the prompt overall, how far away from each other they are, and so on. That contextual analysis is the heart of self-attention.

Because the LLM's job is always to predict the next token, it never tries to "read ahead". Given "the child ate a pie", it learns how "pie" is affected by "child", but not how "child" is affected by "pie." That's because when it sees the partial prompt "the child ate a…", it hasn't seen "pie" yet, so it can't learn anything about how "child" is affected by this yet-unknown next word.

:::{drawio} images/no-math/attention-generally
:::

:::{note} Some terminology
:class: simple
- The LLM jargon for "is affected by" is that the second word {dfn}`attends to` the first --- hence "attention". The "self" in "self-attention" refers to the fact that the prompt is looking at its own, internal relationships.
- The word being affected ("pie") is the {dfn}`query token`
- The word that affects the query token is the {dfn}`key token`

For example, we can say that the query token "pie" attends to the key token "child".

I'll be using these terms below, so it's important to keep them straight. Just remember that the query token is the one asking (querying) a question: "how should I attend to a given token that came before me?" It keys in on each of those preceding tokens one at a time, and then combines all of those answers into a single attention vector.
:::

Let's take a look at the inputs and outputs of this attention layer. The inputs are a vector of vectors, one $d$-dimensional vector for each of the input embeddings. The outputs will also be a vector of vectors, and they'll also be $d$-dimensional.

:::{drawio} images/no-math/attention-flows
:::

So, what powers this transformation? There are lots of things that theoretically could do it, but it turns out that we can answer it efficiently by breaking the problem down to two smaller questions:

1. **How strongly** does the query token attend to the key token?
2. **What** does the key token contribute to the sentence?

Note that "how strongly" is a quantitative question, while "what" is a qualitative question. That means that the first question should be a scalar (recall [above](#how-we-use-scalars-and-vectors)) while the second is a vector --- specifically, a $d$-vector.

:::{drawio} images/no-math/attention-step-1
:::

Let's focus on the "what" question first. Our inputs to the attention layer are $d$-vectors, which we can think of as a $1 \times d$ matrices. If we multiply each of these by a $d \times d$ matrix, then we get a new, different $1 \times d$ matrix, which we can think of as a $d$-vector. We call this the {dfn}`value vector`.

:::{drawio} images/no-math/attention-wv-1
:::

Okay, that was straightforward enough! Now let's turn to the "how strong" question. How can we compute a scalar that describes the relationship between the first word and the second? To do that, we'll break this question down further:

1. **How** does the query token act in relationships?
2. **How** does the key token act in relationships?

Both of these are qualitative questions, so we want a vector for each. We already saw how to do this: we just need a $d \times d$ matrix, one for each question:

:::{drawio} images/no-math/attention-step-3
:::

And now that we have two equal-length vectors, we can calculate their dot product to get the scalar "how strong". We call this the attention {dfn}`attention score`.

:::{drawio} images/no-math/attention-score
:::

:::{important} Weight matrices
All of the transformations used just three matrices: the query, key, and value weight matrices. While there are lots of input embeddings (one per input token), the attention calculations for all of them share these matrices.

For example, every time we look at an input embedding and ask "how does this behave as a query token?", we'll always use the same query matrix. This matrix learns everything about what it means to be a query, across all possible query tokens.
:::

Okay, so what have we calculated so far? For a given query token and key token pair, we've calculated its:

- {dfn}`value vector` (from the key token $\times$ the value weight matrix)
- {dfn}`attention score` (from the dot product of its query vector and key vector, which were in turn calculated from the key token $\times$ the key weight matrix, and similarly for the key)

For a given query token, we'll do this for every key token that the query token attends to:

:::{drawio} images/no-math/attention-values-and-scores
:::

Now we'll just:

- Normalize the scores, so they all add up to 1.0 (in other words, normalize them to percentages).
  - We call these normalized scores the {dfn}`attention weights`
- Multiply each value vector by its attention weight
- Add these weighted vectors to get the {dfn}`context vector`. This vector is what the query token contributes to the attention layer.

:::{drawio} images/no-math/context-vector
:::

Remember that we did this for one given query token. We repeat the process for each query token, and that's the overall attention output.

#### Multi-head attention

As computed above, each attention layer learns more or less one type of relationship between words. For example, an attention layer may learn that verbs go after the grammatical subject, or that if a word is preceded by "the", then the sentence is talking about a specific instance of that word. (In actuality, the relationships aren't always that straightforward.)

But there are a lot of relationships to learn, and we only get one attention layer per transformer block! To help compact things, LLMs use {dfn}`multi-head attention`. This sounds fancy (and the math behind doing it efficiently is slightly tricky), but it basically means that instead of calculating a single attention using $d \times d$-sized weight matrices, we calculate $h$ attentions using $d \times \frac{d}{h}$-sized weight matrices. Each head is a bit less powerful, but in return we get to learn more relationships per transformer block.

#### KV and prompt caching

:::{important} This part saves you money!
If you've heard of "prompt caching" or similar, and how the cached prompt is much cheaper than the uncached portion --- that's what this section explains.
:::

Let's review what happens as the LLM generates, one token at a time, "the child ate a pie." We'll look just at the attention layer, and to keep it simple we'll assume a single-head attention.

First, it calculates the attention for `"the"`:

1. Query token: `"the"`
   1. Key token: `"the"`
      - **matrix multiplication** → value vector $V_{\textqq{the}}$
      - **matrix multiplication** → key vector: $K_{\textqq{the}}$
      - **matrix multiplication** → query vector: $Q_{\textqq{the}}$
      - attention score, weight, context vector

Then it calculates attention for `"the child`". It has no memory of the previous calculations, so it has to start everything from scratch:

1. Query token: `"the"`
   1. Key token: `"the"`
      - **matrix multiplication** → value vector $V_{\textqq{the}}$
      - **matrix multiplication** → key vector: $K_{\textqq{the}}$
      - **matrix multiplication** → query vector: $Q_{\textqq{the}}$
      - attention score, weight, context vector
2. Query token: `"child"`
   1. Key token: `"the"`
      - reuse value vector $V_{\textqq{the}}$
      - reuse key vector: $K_{\textqq{the}}$
      - **matrix multiplication** → query vector: $Q_{\textqq{child}}$
      - attention score, weight, context vector
   2. Key token: `"child"`
      - **matrix multiplication** → value vector $V_{\textqq{child}}$
      - **matrix multiplication** → key vector: $K_{\textqq{child}}$
      - reuse query vector $Q_{\textqq{child}}$
      - attention score, weight, context vector

Note that there are a few vectors that we could compute once and then reuse:

- $V_{\textqq{the}}$
- $K_{\textqq{the}}$
- $Q_{\textqq{child}}$

Even though each round of inference doesn't remember the rounds before it, it's still free to remember and deduplicate the work it does within this round!

Now `"the child ate"`:

1. Query token: `"the"`
   1. Key token: `"the"`
      - **matrix multiplication** → value vector $V_{\textqq{the}}$
      - **matrix multiplication** → key vector: $K_{\textqq{the}}$
      - **matrix multiplication** → query vector: $Q_{\textqq{the}}$
      - attention score, weight, context vector
2. Query token: `"child"`
   1. Key token: `"the"`
      - reuse value vector $V_{\textqq{the}}$
      - reuse key vector: $K_{\textqq{the}}$
      - **matrix multiplication** → query vector: $Q_{\textqq{child}}$
      - attention score, weight, context vector
   2. Key token: `"child"`
      - **matrix multiplication** → value vector $V_{\textqq{child}}$
      - **matrix multiplication** → key vector: $K_{\textqq{child}}$
      - reuse query vector $Q_{\textqq{child}}$ (from the `"the"` key token calculation)
      - attention score, weight, context vector
3. Query token: `"ate"`
   1. Key token: `"the"`
      - reuse value vector $V_{\textqq{the}}$
      - reuse key vector $K_{\textqq{the}}$
      - **matrix multiplication** → query vector: $Q_{\textqq{ate}}$
      - attention score, weight, context vector
   2. Key token: `"child"`
      - reuse value vector $V_{\textqq{child}}$
      - reuse key vector $K_{\textqq{child}}$
      - reuse query vector $Q_{\textqq{ate}}$
      - attention score, weight, context vector
   3. Key token: `"ate"`
      - **matrix multiplication** → value vector $V_{\textqq{ate}}$
      - **matrix multiplication** → key vector: $K_{\textqq{ate}}$
      - reuse query vector $Q_{\textqq{ate}}$
      - attention score, weight, context vector

You can see where this is going! Each new token adds three matrix multiplications, but it _also_ has to redo all of the matrix multiplications that came before it. To predict the token after `"the child ate"`, we need to calculate nine vectors:

- For query token `"the"`:
  - $V_{\textqq{the}}$
  - $K_{\textqq{the}}$
  - $Q_{\textqq{the}}$
- For query token `"child"`:
  - $Q_{\textqq{child}}$
  - $V_{\textqq{child}}$
  - $K_{\textqq{child}}$
- For query token `"ate"`:
  - $Q_{\textqq{ate}}$
  - $V_{\textqq{ate}}$
  - $K_{\textqq{ate}}$

Generally speaking, to run inference on a prompt with $n$ tokens requires $3n$ matrix multiplications per token --- resulting in quadratic growth overall.

But as we're doing this, we can make two observations.

1. We keep recalculating the same key and value vectors over and over.
   - For example, by the time we calculate the context vector for `"ate"`, we've already calculated $V_{\textqq{the}}$ twice.
2. Since we only care about the last [logit](#output-logits), we only need the last query token's context vectors at each step.
   - For example, at `"the child ate"`, we only need the context vector for query token `"ate"`: that's the context vector that will feed into `"ate"`'s logit, and thus predict the next word.

This means we can shortcut almost all of our work if we cache the key and value vectors. To calculate the next logit for `"the child ate"`, we can calculate _only_ the three vectors for `"ate"`, and use the key and value caches for everything before it:

1. Query token: `"ate"`
   1. Key token: `"the"`
      - cached value vector $V_{\textqq{the}}$
      - cached key vector: $K_{\textqq{the}}$
      - **matrix multiplication** → query vector: $Q_{\textqq{ate}}$
      - attention score, weight, context vector
   2. Key token: `"child"`
      - cached value vector $V_{\textqq{child}}$
      - cached key vector: $K_{\textqq{child}}$
      - reuse query vector $Q_{\textqq{ate}}$
      - attention score, weight, context vector
   3. Key token: `"ate"`
      - **matrix multiplication** → value vector $V_{\textqq{ate}}$
      - **matrix multiplication** → key vector: $K_{\textqq{ate}}$
      - reuse query vector $Q_{\textqq{ate}}$
      - attention score, weight, context vector

We've reduced our matrix multiplications from linear growth per token to a constant three: just the query, key, and value vectors for the new token at each pass. Because we're caching the $K$ and $V$ vectors, this optimization is called {dfn}`KV caching`. (Note that the query vector is only ever used for the "current" token, so we don't gain anything from caching it for future rounds.)

LLMs use a combination of KV caching and uncached calculations. At every round of inference, they figure out what prefix of the prompt they've already seen, and use KV caching for that; then they use the normal attention calculation for everything else.

LLM vendors also provide {dfn}`prompt caching`, which is essentially KV caching within a session. Typically, KV caching would only apply within one chunk of generated text: you type something to the LLM, and it generates 100 tokens of output, employing KV caching to make those tokens cheaper. But LLM vendors are stateless, so when you type your next prompt in that session, the chat or coding harness sends the _full_ history of the conversation to the LLM, not just your latest entry. With prompt caching, the vendors save the KV cache even after they return a chunk of generated text to you, so that when your harness sends the next prompt (with its full history), the KV cache is "pre-warmed" with everything that the LLM has already seen.

It's important to note that for this to work, the tokens that fall under the KV cache have to be exactly unchanged. For example, if you built up `"the child ate a pie"` but then switched it to `"the kid ate a pie"`, that would invalidate everything after `"the"`. This is particularly important for things like agentic coding harnesses, which often include system information in the prompt (available skills, operating system, and so on). If this system information changes mid-session, or if they're not careful about presenting it in exactly the same order after each user prompt, the LLM will not be able to use its KV cache for that prompt.

Vendors also have a lifetime for the prompt cache. This is why you may find that each prompt in your session is relatively cheap, but then if you take a break for lunch, your first prompt when you get back is suddenly expensive. The vendor had been using the prompt cache, but it expired, so your first prompt after lunch had to calculate everything from zero.

:::{tip} Why no caching for the FFN?
The FFN doesn't need KV caching. Since each token goes through the FFN completely independently, the approach of only calculating the last logit automatically means we only calculate the FFN for the token corresponding to that last logit.

In other words, attention benefits from caching because it inherently looks back at previous tokens, to calculate their relationships. The FFN doesn't do that looking-back, so it doesn't benefit from caching.
:::

## Summary

Now that we've gone through each component, let's see how they all fit together. This is the ["airplane-level" diagram above](#airplane-level-architecture-diagram), but with all the pieces filled in.

:::{drawio} images/no-math/llm-full
:::

- At the top, we have a vector-of-vectors. "Outer" vector corresponds to one token in the prompt, and each "inner" one is that token's embedding.
- A series of transformer blocks manipulate these embeddings.
  - For attention, all of the embeddings get sucked into the attention layer, and out come attention embeddings, one per each output.
  - For FFNs, each embedding is separately processed: it gets expanded to $4d$, and then reduced back to $d$.
  - Residuals keep inputs and outputs connected at both steps, and across transformer blocks.
- Finally, the [output projection](#output-projection) transforms each embedding into a [logit](#output-logits) that predicts the corresponding token's next token.

A real LLM has many more transformer blocks: GPT 2's smallest model had 12 and GPT 3's largest model had 96.

## Next up: *the real math!*

At this point, you have a pretty solid understanding of the LLM's architecture. But of course, we've been doing it without any math.

The rest of this book will go into the gory details. I'll start with going over the basic mathematical objects (vectors, matrices, and tensors) in detail; then I'll get into what makes each one of the components described above tick, down to the multiplications and additions.
