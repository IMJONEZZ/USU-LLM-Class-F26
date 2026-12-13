concrete DynamicTranslatorSpa of DynamicTranslator =
  GrammarSpa, ExtendSpa **
  open ParadigmsSpa in {

  lin
    -- Nouns
    DynN_Masc s = mkN s.s masculine ;
    DynN_Fem s = mkN s.s feminine ;

    -- Nouns with explicitly supplied plural forms
    DynNPluralMasc s p = mkN s.s p.s masculine ;
    DynNPluralFem s p = mkN s.s p.s feminine ;

    -- Proper names
    DynPNMasc s = mkPN s.s masculine ;
    DynPNFem s = mkPN s.s feminine ;

    -- Adjectives and adverbs
    DynA s = mkA s.s ;
    DynAdv s = mkAdv s.s ;

    -- Regular verbs
    DynV s = mkV s.s ;
    DynV2 s = mkV2 (mkV s.s) ;
    DynV3 s = mkV3 (mkV s.s) ;
}
