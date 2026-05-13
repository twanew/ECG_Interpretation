## Background

With the rapid development of Multimodal Large Language Models (MLLMs), such advanced systems have demonstrated great potential in assisting patients and optimizing healthcare service workflows and clinical decision-making by integrating multimodal information including text, images, and medical data. As a non-invasive physiological indicator detection method, Electrocardiography (ECG) serves as a crucial tool for screening early cardiac lesions in patients. Most existing algorithms treat ECG data as temporal physiological signals and only focus on classification tasks. Such models can only act as auxiliary tools for physicians and cannot directly serve patients. To address the aforementioned limitations, this paper designs and implements a multimodal large language model capable of generating ECG diagnostic reports.

## A. Architecture and General Workflow

ECG interpretation adopts an end-to-end diagnostic report generation pipeline. First, ECG signals are processed by an ECG encoder to convert temporal signals into feature representations. To achieve fine-grained alignment between features and diagnostic reports, this paper proposes a Channel Purification Guided Cross-Modal Knowledge Distillation Network (CPKDNet) for intelligent analysis of ECG images. Subsequently, referring to the design of LLaVa-v1.5, a two-layer Multi-Layer Perceptron (MLP) adapter is adopted. Through pre-training and fine-tuning, the feature space of the ECG encoder is aligned with that of the Large Language Model (LLM).

Meanwhile, a Graph Retrieval-Augmented Generation (GraphRAG) module is constructed in this study. It leverages vector retrieval and keyword retrieval to mitigate the hallucination problem in medical knowledge generation. Ultimately, an ECG diagnostic large language model with report generation capability is established.

## B. ECG Encoder

This paper proposes a Channel Purification Guided Cross-Modal Knowledge Distillation Network (CPKDNet) for intelligent classification and diagnosis of ECG images. Figure 1 illustrates the overall architecture of the proposed CPKDNet. The model adopts a teacher-student dual-model convolutional neural network architecture, integrating channel attention mechanism and cross-modal knowledge distillation technology. Its core design is to transfer disease diagnosis knowledge from the ECG signal domain to the ECG image classification task, so as to resolve the cross-modal domain gap. Additionally, it alleviates training bias caused by imbalanced categories of medical ECG data and the imbalance between positive and negative samples in multi-label tasks. Specifically, the teacher model takes one-dimensional ECG signals as input, while the student model takes two-dimensional ECG images as input. Features extracted by both models are fed into a classification head composed of a channel purification attention module and fully connected layers to complete disease prediction.

![img](D:/study_notebook/TyporaNoteBook/photo_typora/1778660192289-d8f4bc88-5998-4660-9eb8-a9cb30b552df-17786647745773.png)

## C. Multimodal Instruction Tuning and Inference

The modal interface for ECG analysis borrows the design of LLaVA-v1.5: ECG encoding vectors are embedded in the form of text tokens and fed into the large language model. Given the discrepancy between the feature spaces of ECG signals and text, a two-layer MLP adapter is employed for feature transformation.

Model training consists of two stages: feature alignment pre-training and instruction tuning. The ECG encoder is frozen throughout both stages. In the feature alignment stage, only the linear projection layers are trained while the large language model remains frozen. In the tuning stage, Low-Rank Adaptation (LoRA) is adopted to train the large language model.

## D. Hallucination Elimination and Visualized Output

ECG analysis integrates three core modules to optimize the quality of ECG diagnostic report generation.

1. **GraphRAG Module**

   A knowledge graph is constructed based on two authoritative cardiology textbooks. Retrieval-Augmented Generation (RAG) technology is adopted to effectively alleviate hallucinations when the model generates medical content, ensuring the generated text conforms to authoritative medical knowledge.

2. **Vector Retrieval + Keyword Retrieval**

   After obtaining associated entity information via knowledge graph retrieval, the large model generates query questions for supplementary information. Relevant details are then retrieved from the vector database and Elasticsearch (ES) database. Afterwards, RRF fusion and reranking model are used to sort the retrieved results. A relative threshold is applied for filtering: the differences in reranking scores are calculated to identify the point where scores drop sharply. Only documents before the abrupt drop are retained, with a maximum of Top-5 results kept.

3. **Diagnostic Review and Traceability**

   Finally, the user query, ECG analysis results, knowledge graph outputs, and professional knowledge from vector retrieval are input into the large model to generate the final diagnostic report via Chain-of-Thought (CoT) reasoning. A subsequent review phase is conducted to audit the model outputs and verify that each diagnostic conclusion has credible supporting evidence.

   ![image-20260513173653176](../../TyporaNoteBook/photo_typora/image-20260513173653176-17786682015111.png)