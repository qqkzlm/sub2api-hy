package service

func resolveOpenAIForwardModel(account *Account, requestedModel, defaultMappedModel string) string {
	if account == nil {
		if defaultMappedModel != "" {
			return defaultMappedModel
		}
		return requestedModel
	}

	mappedModel, matched := account.ResolveMappedModel(requestedModel)
	if !matched {
		if defaultMappedModel != "" {
			mappedModel, matched = account.ResolveMappedModel(defaultMappedModel)
			if !matched {
				return defaultMappedModel
			}
		} else {
			return requestedModel
		}
	}
	return mappedModel
}
