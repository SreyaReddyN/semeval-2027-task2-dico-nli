"""Independent supervised objectives and a two-head RoBERTa classifier."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import RobertaModel, RobertaPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.roberta.modeling_roberta import RobertaClassificationHead


@dataclass
class HierarchicalOutput(SequenceClassifierOutput):
    binary_logits: torch.Tensor = None
    directional_logits: torch.Tensor = None


def compose(binary, directional):
    gate = binary.float().log_softmax(-1)
    return torch.cat((gate[:, :1] + directional.float().log_softmax(-1), gate[:, 1:]), dim=-1)


class HierarchicalRoberta(RobertaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.directional_head = RobertaClassificationHead(config)
        self.directional_head.out_proj = torch.nn.Linear(config.hidden_size, 3)
        self.binary_head = RobertaClassificationHead(config)
        self.binary_head.out_proj = torch.nn.Linear(config.hidden_size, 2)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        hidden = self.roberta(input_ids=input_ids, attention_mask=attention_mask, **kwargs)[0]
        binary = self.binary_head(hidden)
        directional = self.directional_head(hidden)
        return HierarchicalOutput(logits=compose(binary, directional),
                                  binary_logits=binary, directional_logits=directional)


def load_classifier(model_id, config, **kwargs):
    from transformers import AutoModelForSequenceClassification

    if getattr(config, 'dico_classifier_type', 'standard') == 'hierarchical':
        if config.model_type != 'roberta':
            raise ValueError('The hierarchical classifier requires a RoBERTa backbone')
        factory = HierarchicalRoberta
    else:
        factory = AutoModelForSequenceClassification
    return factory.from_pretrained(model_id, config=config, **kwargs)


def item_objective(output, labels, weights, gamma, smoothing, alpha):
    labels = labels.to(output.logits.device)
    if isinstance(output, HierarchicalOutput):
        binary = F.cross_entropy(output.binary_logits.float(), (labels == 3).long(), reduction='none')
        positive = labels < 3
        directional = F.cross_entropy(output.directional_logits.float(), labels.clamp(max=2),
                                      reduction='none')
        return (binary + alpha * directional * positive) * weights[labels]
    logits = output.logits.float()
    loss = F.cross_entropy(logits, labels, reduction='none', label_smoothing=smoothing)
    if gamma:
        log_pt = logits.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
        # Clamp before pow so fractional gamma has finite gradients at p=1.
        loss = loss * (-torch.expm1(log_pt)).clamp_min(1e-12).pow(gamma)
    return loss * weights[labels]
