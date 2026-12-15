export function CaveatBanner() {
  return (
    <aside className="caveat-banner" aria-label="Interpretation Caveat">
      <strong>Interpretation note:</strong> Attention weights trace potential
      pathways where information may flow between tokens&mdash;they do not prove
      that BERT &ldquo;understands&rdquo; a linguistic relationship, and high
      attention by itself is not a causal explanation.
    </aside>
  );
}
