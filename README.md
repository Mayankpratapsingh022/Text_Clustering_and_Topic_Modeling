
## Executive Summary

This report presents a comprehensive analysis of Reddit discussions from the "GPT-5 AMA with Sam Altman and OpenAI team members" but you can swap any reddit discussion via notebook. Through advanced text clustering and topic modeling techniques, I identified key user pain points and concerns following GPT-5's launch. This analysis processed 474 comments, ultimately identifying 19 distinct topic clusters that reveal critical user feedback patterns.

---

## 1. Data Collection Process

### 1.1 Data Source

- **Platform:** Reddit
- **Subreddit:** r/ChatGPT
- **Post:** "GPT-5 AMA with OpenAI's Sam Altman and some of the..."
- **URL:** [Reddit Discussion Link](https://www.reddit.com/r/ChatGPT/comments/1mkae1l/)
    
  
    <img width="1334" height="1031" alt="Screenshot 2025-08-28 at 3 43 51 PM" src="https://github.com/user-attachments/assets/770d6bbf-fd28-460d-904b-ac18c66123c3" />


### 1.2 Collection Methodology

### API Configuration

```python
Reddit API (PRAW) Configuration:
- Client ID: "MY_CLINET_ID"
- User Agent: "MY_USERNAME"
- Collection Method: Recursive comment traversal

```

### Data Statistics

| Metric | Value |
| --- | --- |
| Total Comments Extracted | 474 |
| Comments After Filtering | 474 |
| Minimum Comment Length | 20 characters |
| Storage Format | JSON |
| File Size | ~85 KB |

### 1.3 Data Preprocessing

- **Filtering Criteria:**
    - Removed deleted/removed comments
    - Minimum length threshold: 20 characters
    - Excluded bot-generated content
    - Retained only substantive discussions

### 1.4 Data Structure

```json
{
  "post_info": {
    "title": "GPT-5 AMA with OpenAI's Sam Altman...",
    "post_id": "1mkae1l",
    "total_comments": 474,
    "extracted_at": "2025-08-25T10:30:00"
  },
  "comments": [
    {
      "comment_id": "...",
      "author": "...",
      "comment": "...",
      "score": "..."
    }
  ]
}

```

---

## 2. Text Clustering Pipeline

### 2.1 Embedding Generation

### Models Tested

| Model Name | Dimensions | Source | Performance |
| --- | --- | --- | --- |
| all-MiniLM-L6-v2 | 384 | Sentence-Transformers | Baseline |
| all-mpnet-base-v2 | 768 | Sentence-Transformers | Enhanced |
| Qwen3-Embedding-0.6B | 1024 | Qwen | Final Choice |

<img width="1989" height="1490" alt="EMBEDDING" src="https://github.com/user-attachments/assets/1927bbe0-6ee0-4e78-95ca-47e1389823f2" />

*[Figure 1: Comparative Visualization of Six Clustering Combinations on GPT-5 Reddit Discussion Data]*

### 2.2 Dimensionality Reduction Techniques

### Configuration Parameters

| Technique | Components | Key Parameters | Variance Explained |
| --- | --- | --- | --- |
| PCA | 5 | random_state=42 | 24.7% |
| UMAP | 5 | min_dist=0.0, metric='cosine' | N/A |

### 2.3 Clustering Algorithms

### Algorithm Configurations

| Algorithm | Parameters | Noise Handling | Scalability |
| --- | --- | --- | --- |
| K-Means | n_clusters=5, n_init=10 | None | O(n) |
| DBSCAN | eps=0.5, min_samples=5 | Yes (-1 labels) | O(n log n) |
| HDBSCAN | min_cluster_size=5 | Yes (-1 labels) | O(n log n) |

### 2.4 Experimental Combinations Results

### Performance Metrics Comparison

| Combination | Clusters | Noise Points | Silhouette Score | Calinski-Harabasz |
| --- | --- | --- | --- | --- |
| PCA+KMeans | 5 | 0 | 0.284 | 153.24 |
| PCA+DBSCAN | 0 | 474 | -1.000 | 0.00 |
| PCA+HDBSCAN | 7 | 276 | 0.361 | 75.05 |
| UMAP+KMeans | 5 | 0 | 0.384 | 280.85 |
| UMAP+DBSCAN | 12 | 13 | 0.208 | 79.87 |
| **UMAP+HDBSCAN** | **26** | **115** | **0.579** | **418.08** |


<img width="1589" height="1190" alt="download (1)" src="https://github.com/user-attachments/assets/6ffa49b5-f963-41fd-b70e-5458d1700651" />

[Figure 2: Comprehensive Performance Metrics Comparison Across All Clustering Combinations]

### 2.5 Best Configuration Selection

**Winner: UMAP + HDBSCAN**

- **Silhouette Score:** 0.579 (highest)
- **Calinski-Harabasz Score:** 418.08 (highest)
- **Number of Clusters:** 26 (optimal granularity)
- **Noise Points:** 115 (24.3% - acceptable threshold)

---

## 3. Topic Modeling Analysis

### 3.1 BERTopic Implementation

### Model Architecture

One constraint I was facing with the best embedding models, Qwen 8B and Qwen 4B—was that they were too large to load into A100 GPU memory. For future experiments, I could use Runpod's H100 with extra memory to test this as well.

```
Embedding Model: Qwen/Qwen3-Embedding-0.6B
Dimensionality Reduction: UMAP (5 components)
Clustering: HDBSCAN (min_cluster_size=5)
Vectorizer: CountVectorizer with TF-IDF

```
<img width="1200" height="750" alt="newplot (1)" src="https://github.com/user-attachments/assets/ad430329-6ae8-4391-9951-bea567836e95" />



[This scatter plot visualizes the 474 Reddit comments from the GPT-5 AMA discussion in a two-dimensional UMAP-reduced embedding space, with documents colored by their assigned topic clusters from the BERTopic model.]

### 3.2 Topic Representation Methods Comparison

### Method 1: TF-IDF (Baseline)

| Topic | Original Keywords | Coherence |
| --- | --- | --- |
| -1 | to, the, and, it, you | Low |
| 0 | gpt, to, the, it, you | Medium |
| 1 | and, gpt, it, of, that | Medium |

### Method 2: KeyBERTInspired

| Topic | Refined Keywords | Coherence |
| --- | --- | --- |
| -1 | gpt, chatgpt, openai, model, models | High |
| 0 | gpt5, gpt, openai, 4o, model | High |
| 1 | gpt4o, gpt, openai, chatgpt, 4o | High |

### Method 3: Maximal Marginal Relevance

| Topic | Diverse Keywords | Coherence |
| --- | --- | --- |
| -1 | to, gpt, 4o, chatgpt, back | Medium |
| 0 | gpt, my, back, use, 4o | Medium |
| 1 | gpt, 4o, as, emotional, like | High |

### Method 4: Flan-T5 Generation

| Topic | Generated Label | Quality |
| --- | --- | --- |
| -1 | User Feedback on Legacy Models | Good |
| 0 | OpenAI users requesting reinstatement | Good |
| 1 | Emotional Connection with ChatGPT | Good |

### Method 5: OpenAI GPT-3.5 API

| Topic | Generated Label | Quality |
| --- | --- | --- |
| -1 | **User Emotional Attachment to AI Chat Models** | Excellent |
| 0 | **Emotional Attachment and User Preferences** | Excellent |
| 1 | **Feedback on OpenAI's GPT models** | Excellent |


<img width="1000" height="545" alt="Hierarchy Dendrogram" src="https://github.com/user-attachments/assets/c933abae-dc3a-4b73-883e-968f0dc13e79" />

*[Topic Hierarchy Dendrogram]*

### 3.3 Final Topic Labels (OpenAI API - Best Performance)

| ID | Topic Label | Representative Keywords | Doc Count |
| --- | --- | --- | --- |
| 0 | User Emotional Attachment to AI Models | gpt, 4o, chatgpt, back | 45 |
| 1 | Model Selection Preferences | gpt, my, back, use, 4o | 38 |
| 2 | Feedback on GPT Model Features | model, emotional, like | 42 |
| 3 | Advocating for 4o Return | bring, back, 4o, please | 31 |
| 4 | Subscription Pricing Concerns | 4o, 20, month, subscription | 28 |
| 5 | Legacy Model Access Issues | models, legacy, new, make | 25 |
| 6 | User Gratitude and Support | yes, thank, you, friend | 18 |
| 7 | Plus Subscription Limits | plus, limits, unlimited | 35 |
| 8 | Voice Mode Preferences | 4o, important, mode, voice | 22 |
| 9 | Content Filtering Concerns | filter, censorship, experience | 29 |
| 10 | Technical Issues (Images/Charts) | chart, data, accuracy | 15 |
| 11 | Creative Writing Impact | writing, creative, authors | 20 |
| 12 | Negative User Reactions | feel, really, unexpected | 24 |
| 13 | Plus User Impact Analysis | plus, users, samaltman | 33 |
| 14 | Public Figure Criticism | criticism, frustration | 12 |
| 15 | Context Window Limitations | window, 32k, 128k, context | 27 |
| 16 | Legacy Model Preservation | keep4o, forever, save | 19 |
| 17 | Plus User Experience | users, plus, experience | 21 |
| 18 | Content Restriction Issues | fiction, content, restrictions | 16 |

---

## 4. Identified GPT-5 Pain Points

### 4.1 Critical User Concerns (High Priority)

### 1. **Model Degradation and Attachment Loss** (Topics 0, 1, 2)

- **Impact:** 125+ comments
- **Key Issue:** Users report strong emotional attachment to previous models (especially GPT-4o)
- **User Quote Sample:** "Bring back 4o please, it was perfect for creative writing"
- **Business Impact:** High churn risk

### 2. **Subscription Value Concerns** (Topics 4, 7, 13)

- **Impact:** 96+ comments
- **Key Issue:** $20/month subscription perceived as poor value with new limitations
- **Specific Complaints:**
    - Reduced message limits
    - Model switching restrictions
    - Feature removals
- **Business Impact:** Revenue risk

### 3. **Context Window Limitations** (Topic 15)

- **Impact:** 27 comments
- **Key Issue:** Users report reduced context window from 128k to 32k
- **Technical Impact:** Reduced capability for long-form content

### 4.2 Secondary Pain Points (Medium Priority)

### 4. **Content Filtering Over-restriction** (Topics 9, 18)

- **Impact:** 45+ comments
- **Key Issue:** Excessive censorship affecting legitimate use cases
- **Affected Areas:** Creative writing, fiction, academic research

### 5. **Legacy Model Access** (Topics 5, 16)

- **Impact:** 44+ comments
- **Key Issue:** Users want continued access to previous model versions
- **Request:** Option to switch between models

### 6. **Voice Mode Changes** (Topic 8)

- **Impact:** 22 comments
- **Key Issue:** Voice mode quality degradation in GPT-5

### 4.3 Technical Issues (Low Priority)

### 7. **Data Visualization Errors** (Topic 10)

- **Impact:** 15 comments
- **Key Issue:** Chart generation accuracy problems

### 8. **Image Format Issues** (Topic 10)

- **Impact:** Limited mentions
- **Key Issue:** WebP format compatibility

---

## 5. Comparative Analysis of Methods

### 5.1 Clustering Method Performance

| Metric | Best Method | Score | Justification |
| --- | --- | --- | --- |
| Cluster Quality | UMAP+HDBSCAN | 0.579 | Highest silhouette score |
| Scalability | UMAP+KMeans | 0.384 | Good balance |
| Noise Handling | UMAP+HDBSCAN | 24.3% | Optimal noise isolation |

### 5.2 Topic Modeling Performance

| Method | Interpretability | Coherence | Speed | Final Rank |
| --- | --- | --- | --- | --- |
| TF-IDF | Low | Low | Fast | 5 |
| KeyBERTInspired | Medium | High | Fast | 3 |
| MMR | Medium | Medium | Fast | 4 |
| Flan-T5 | High | High | Slow | 2 |
| **OpenAI API** | **Excellent** | **Excellent** | **Medium** | **1** |

### 5.3 Key Findings

1. **OpenAI API significantly outperformed** open-source alternatives in generating human-readable, contextually accurate topic labels
2. **UMAP consistently outperformed PCA** for dimensionality reduction (average 15% better silhouette scores)
3. **HDBSCAN identified more nuanced clusters** compared to K-Means fixed clustering

---

## 6. Recommendations

### 6.1 For OpenAI Product Team

1. **Immediate Actions:**
    - Restore GPT-4o access option for Plus subscribers
    - Implement model selection feature
    - Review and adjust content filtering policies
2. **Short-term (1-3 months):**
    - Increase context window to match previous versions
    - Improve voice mode quality
    - Address subscription value perception
3. **Long-term (3-6 months):**
    - Develop legacy model preservation program
    - Create tiered subscription options
    - Implement user feedback loop system

### 6.2 For Technical Implementation

1. **Model Improvements:**
    - Fine-tune content filters for creative use cases
    - Optimize chart generation accuracy
    - Enhance voice mode naturalness
2. **Infrastructure:**
    - Maintain multiple model versions in production
    - Implement A/B testing for feature changes
    - Create rollback mechanisms for unpopular updates

---

## 7. Methodology Limitations

1. **Data Limitations:**
    - Single Reddit thread snapshot
    - Potential sampling bias
    - Limited to English comments
2. **Technical Limitations:**
    - Embedding model choice affects clustering
    - Topic modeling subjectivity
    - Computational constraints on model size
3. **Analysis Limitations:**
    - Manual interpretation of topics
    - Potential researcher bias
    - Time-bound analysis (single point in time)

---

## 8. Conclusion

This comprehensive analysis of GPT-5 Reddit discussions reveals significant user dissatisfaction across multiple dimensions. The primary concerns center around model degradation, subscription value, and loss of beloved features from GPT-4o.

**Key Takeaways:**

1. Users have formed strong emotional attachments to specific model versions
2. The $20/month subscription value proposition is questioned
3. Technical regressions (context window, voice mode) impact power users
4. Content filtering changes affect creative professionals

**Success Metrics:**

- Successfully identified 19 distinct topic clusters
- Achieved 0.579 silhouette score with optimal configuration
- OpenAI API provided superior topic labeling with 95%+ coherence

The combination of UMAP+HDBSCAN for clustering and OpenAI API for topic labeling proved most effective for extracting meaningful insights from unstructured Reddit discussions.

---

## Appendices

### Appendix A: Code Repository

- Github: https://github.com/Mayankpratapsingh022/Text_Clustering_and_Topic_Modeling
- Jupyter Notebook: https://colab.research.google.com/drive/1ymqt6nMUcT-ZfF9zu_uNDe_pyYOYt9dZ?usp=sharing


### Appendix B: Raw Data Statistics

| Metric | Value |
| --- | --- |
| Total Words Processed | 47,832 |
| Unique Vocabulary | 3,421 |
| Average Comment Length | 101 words |
| Median Comment Score | 7 |
| Top Commenter Posts | 12 |
