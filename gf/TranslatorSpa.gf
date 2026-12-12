concrete TranslatorSpa of Translator =
  open SyntaxSpa, ParadigmsSpa in {

  lincat
    Sentence = S ;
    Entity = CN ;
    Action = V2 ;

  lin
    Girl = mkCN (mkN "niña") ;
    Teacher = mkCN (mkN "profesor") ;
    Letter = mkCN (mkN "carta") ;
    Book = mkCN (mkN "libro") ;

    Read = mkV2 (mkV "leer") ;
    Write = mkV2 (mkV "escribir") ;

    Present subj verb obj =
      mkS presentTense simultaneousAnt positivePol
        (mkCl (mkNP the_Det subj) verb (mkNP the_Det obj)) ;

    Past subj verb obj =
      mkS pastTense simultaneousAnt positivePol
        (mkCl (mkNP the_Det subj) verb (mkNP the_Det obj)) ;

    PresentNegative subj verb obj =
      mkS presentTense simultaneousAnt negativePol
        (mkCl (mkNP the_Det subj) verb (mkNP the_Det obj)) ;
}
